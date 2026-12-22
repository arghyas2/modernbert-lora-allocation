"""Fit one configuration and seed, then export its best validation predictions.

This is the training process launched by run_suite or by smoke. It combines
common settings, the pilot's physical batch size, prepare_data artifacts
and a model.Classifier. runtime supplies shuffling, timing and prediction.
See report §§3.3–3.5 and Table 2 for the shared protocol, and §§4.4 and 5.1
for the cost measurements and validation curves.

Each run keeps a recovery checkpoint (last.pt), validation-selected weights
(best.pt), logs and a completion record. evaluate later uses best.pt on
the locked test inventory. This loop never uses test scores.
"""
import argparse
import math
import os
import fcntl
import torch
from datasets import load_from_disk
from transformers import get_linear_schedule_with_warmup
from .common import DATA, OUTPUT, CONFIGS, digest, code_digest, read, write, settings
from .model import build
from .runtime import (seed_all, rng_state, restore_rng, now, amp, hardware, loader,
                      save_checkpoint, load_checkpoint, predict)

def run(name, seed, cfg, batch, smoke=False, stop_after=None, _test_cpu=False):
    """Train or resume one run, skipping a matching completed run.

    Args:
        name: Configuration key in CONFIGS, including the head-only baseline.
        seed: Integer controlling initialization and training order.
        cfg: Settings dict from common.settings, possibly shortened for smoke.
        batch: Physical batch size, a positive divisor of the effective size.
        smoke: Use 128 training and 64 validation rows in a separate tree.
        stop_after: Optional global optimizer step at which to save and exit.
        _test_cpu: Allow CPU execution for isolated smoke fixtures only.

    Writes checkpoints and JSON records under OUTPUT. An incompatible
    identity raises AssertionError before any existing run is reused. An
    active writer holds a nonblocking lock, so a competing writer fails.
    """
    assert _test_cpu or torch.cuda.is_available(), 'Research training requires a CUDA GPU'
    assert _test_cpu or torch.cuda.is_bf16_supported(), 'BF16 is required'
    assert batch > 0 and cfg['effective_batch'] % batch == 0
    assert not _test_cpu or smoke, 'CPU mode is only for isolated correctness tests'
    device = torch.device('cpu' if _test_cpu else 'cuda')
    manifest = read(DATA / 'manifest.json')
    # The protocol is shared across the matrix. The identity also
    # distinguishes placement, seed and smoke status. A source-text change
    # therefore conflicts even if the parameter shapes are identical.
    protocol = dict(settings=cfg, physical_batch=batch, data=manifest, code=code_digest(), hardware=hardware())
    identity = dict(protocol=protocol, name=name, seed=seed, smoke=smoke)
    run_dir = OUTPUT / ('smoke' if smoke else 'research') / name / f'seed_{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    # OS lock is released automatically after crash; no stale lock cleanup required.
    lock = open(run_dir / '.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config_path = run_dir / 'config.json'
    # Check identity before honoring the completion marker. Otherwise a
    # changed experiment could silently inherit a previous run's scores.
    if config_path.exists():
        assert read(config_path) == identity, f'Conflicting configuration: {run_dir}'
    else:
        write(config_path, identity)
    if (run_dir / 'complete.json').exists():
        print('Skipping completed:', run_dir)
        return
    seed_all(seed)
    model = build(name, seed, manifest['model_revision']).to(device)
    data = load_from_disk(DATA / 'tokenized')
    train, val = data['train'], data['validation']
    if smoke:
        train, val = train.select(range(128)), val.select(range(64))
    # Table 2 assigns the same head rate (1e-3) in every run and a
    # tenfold smaller rate (1e-4) to adapters. The head-only baseline
    # has no second parameter group. Frozen weights never enter AdamW.
    groups = [dict(params=list(model.head.parameters()), lr=cfg['classifier_lr'])]
    adapters = [p for n,p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')]
    if adapters:
        groups.append(dict(params=adapters, lr=cfg['adapter_lr']))
    # AdamW tracks moving averages of gradients and squared gradients
    # to scale each coordinate's update. Separately, decay multiplies
    # weights by (1 - learning_rate * weight_decay) per step. The same
    # decay coefficient 0.01 applies even to the classifier bias.
    opt = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    # The physical batch fits in memory. Accumulating gradients from
    # 64/batch such microbatches gives one full update on 64 articles.
    # The reported pilot selected 64, so there was no extra accumulation.
    accum = cfg['effective_batch'] // batch
    n_batches = math.ceil(len(train) / batch)
    # Round up to keep the tail. 108,000 = 1,687 * 64 + 32, giving
    # 1,688 updates per epoch. Three passes process 324,000 examples
    # in 5,064 updates, even if an earlier checkpoint wins validation.
    per_epoch = math.ceil(n_batches / accum)
    total_steps = per_epoch * cfg['epochs']
    # For each group, ramp from zero to its own peak over the first
    # ceil(0.06 * 5,064) = 304 steps, then decay linearly to zero.
    # The schedule advances per optimizer update, not per microbatch.
    scheduler = get_linear_schedule_with_warmup(opt, math.ceil(total_steps * cfg['warmup']), total_steps)
    state = dict(epoch=0, next_batch=0, step=0, examples=0, best_accuracy=-1., best_epoch=None,
                 train_seconds=0., wall_seconds=0., steady_seconds=0., steady_examples=0,
                 peak_allocated=0, peak_reserved=0, history=[], steps=[])
    last_path = run_dir / 'last.pt'
    # Restore AdamW moments and schedule position as well as parameters.
    # Restoring RNG last undoes random draws made during reconstruction.
    # Only committed work counts. A crash can require replaying later steps.
    if last_path.exists():
        ck = load_checkpoint(last_path)
        assert ck['identity'] == identity
        model.load_trainable(ck['weights'])
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        state = ck['state']
        restore_rng(ck['rng'])
    # Wall timing starts after setup and recovery. Adding the saved
    # duration excludes downtime between sessions. Validation, logging
    # and checkpoint writes within this session contribute to wall time.
    session_start = now()
    previous_wall = state['wall_seconds']
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    def checkpoint(path):
        """Save a consistent recovery point between optimizer updates.

        Args:
            path: Path for the latest resumable snapshot.

        Updates elapsed wall time just before writing. The cursor points to
        the next physical batch. No partially accumulated gradient is needed.
        """
        state['wall_seconds'] = previous_wall + now() - session_start
        save_checkpoint(path, dict(identity=identity, weights=model.trainable_state(), optimizer=opt.state_dict(),
                                   scheduler=scheduler.state_dict(), rng=rng_state(), state=state))

    for epoch in range(state['epoch'], cfg['epochs']):
        # Validation leaves the module in eval mode. Re-enable training
        # behavior such as dropout independently of requires_grad flags.
        model.train()
        # Reset peaks before training each epoch so validation peaks are
        # excluded. The CUDA allocator can still hold cached blocks.
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        batches = loader(train, batch, seed, epoch, shuffle=True)
        opt.zero_grad(set_to_none=True)
        step_start = now()
        group_loss = 0.
        group_seen = 0
        # Loader generator is isolated; skipped batches do not consume training RNG.
        for bi, item in enumerate(batches):
            # Rebuild the saved epoch's permutation, then discard batches
            # already accounted for. Exclude replay overhead from step time.
            if epoch == state['epoch'] and bi < state['next_batch']:
                step_start = now()
                continue
            if bi % accum == 0:
                group_loss = 0.
                group_seen = 0
            # All microbatches in an update share one denominator. Find
            # the first article in this group, then count what remains.
            # Dividing the final 32 examples by 64 would halve their
            # mean gradient. Averaging unequal microbatch means would
            # overweight the shorter one.
            start_index = (bi // accum) * accum * batch
            group_size = min(cfg['effective_batch'], len(train) - start_index)
            item = {k:v.to(device, non_blocking=True) for k,v in item.items()}
            labels = item.pop('labels')
            with amp(device):
                # For N examples, the forward pass maps token IDs and
                # masks to logits [N, 4]. labels holds N true class IDs.
                # For logits z, target y and softmax probabilities p,
                # the loss is -log p[y] = log(sum_j exp(z[j])) - z[y],
                # summing over classes j. Assigning little probability
                # to the correct label incurs a large penalty. PyTorch
                # computes this from raw scores. Sum before normalizing.
                loss_sum = torch.nn.functional.cross_entropy(model(**item), labels, reduction='sum')
                loss = loss_sum / group_size
            # Backpropagate each share of the group mean. PyTorch adds
            # to .grad until zero_grad, so the update sees one gradient
            # averaged over all examples in this group. Detach the log
            # value to avoid retaining its computation graph.
            loss.backward()
            group_loss += loss_sum.detach().float().item()
            group_seen += len(labels)
            if (bi + 1) % accum == 0 or bi + 1 == n_batches:
                # Clip the joint L2 norm once, after accumulation. If
                # the norm exceeds 1, rescale all gradients together to
                # limit large updates while preserving their direction.
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['clip'])
                # Apply gradients at the current rates, prepare the next
                # rates (the ones logged below), then clear accumulated
                # gradients before the next update.
                opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
                # runtime.now waits for CUDA. This interval covers batch
                # fetch/transfer, forward, backward and update. It ends
                # before checkpoint I/O and epoch validation.
                elapsed = now() - step_start
                state['step'] += 1
                state['examples'] += group_seen
                state['train_seconds'] += elapsed
                # Exclude the first ten updates once per run to reduce
                # startup effects in steady throughput. They still count
                # toward training-loop time and the learning schedule.
                if state['step'] > 10:
                    state['steady_seconds'] += elapsed
                    state['steady_examples'] += group_seen
                if device.type == 'cuda':
                    # Allocated bytes track live tensor storage. Reserved
                    # bytes include cached blocks PyTorch can reuse. Read
                    # peaks since the epoch reset and retain run maxima.
                    state['peak_allocated'] = max(state['peak_allocated'], torch.cuda.max_memory_allocated())
                    state['peak_reserved'] = max(state['peak_reserved'], torch.cuda.max_memory_reserved())
                # Advance the cursor before saving so recovery cannot
                # apply a committed optimizer update twice.
                state['next_batch'] = bi + 1
                state['steps'].append(dict(step=state['step'], epoch=epoch+1, loss=group_loss/group_seen,
                                           lr=scheduler.get_last_lr(), seconds=elapsed))
                if state['step'] % cfg['checkpoint_steps'] == 0 or state['step'] == stop_after:
                    checkpoint(last_path)
                    print(f"{name} seed={seed}: step {state['step']}/{total_steps}, loss={group_loss/group_seen:.4f}", flush=True)
                if state['step'] == stop_after:
                    print('Stopped after checkpoint for resume check:', run_dir)
                    return
                step_start = now()
        # One validation measurement per epoch gives a comparable
        # learning curve without repeatedly inspecting the test set.
        metrics, rows = predict(model, val, batch, device, manifest['classes'])
        print(f"{name} seed={seed}: epoch {epoch+1}/{cfg['epochs']}, validation accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}", flush=True)
        state['history'].append(dict(epoch=epoch+1, step=state['step'], **metrics))
        # Strict improvement keeps the earliest epoch on a tie. A best
        # score selects weights for inference, never shortens training.
        if metrics['accuracy'] > state['best_accuracy']:
            state['best_accuracy'] = metrics['accuracy']
            state['best_epoch'] = epoch+1
            # This checkpoint is inference-only. last.pt contains the resumable transaction.
            save_checkpoint(run_dir / 'best.pt', dict(identity=identity, weights=model.trainable_state(), epoch=epoch+1))
        # An epoch checkpoint resumes at the next permutation. A step
        # checkpoint at the final batch can still have validation due.
        state['epoch'] = epoch+1
        state['next_batch'] = 0
        checkpoint(last_path)
        write(run_dir / 'logs.json', dict(epochs=state['history'], steps=state['steps']))
    assert state['step'] == total_steps
    assert state['examples'] == len(train) * cfg['epochs']
    # Finish timing before final best-checkpoint prediction export.
    state['wall_seconds'] = previous_wall + now() - session_start
    # Use exactly the selected weights for the exported predictions.
    # The final training weights may differ (head-only seed 43 in §3.3).
    best = load_checkpoint(run_dir / 'best.pt')
    model.load_trainable(best['weights'])
    metrics, rows = predict(model, val, batch, device, manifest['classes'])
    write(run_dir / 'validation_predictions.json', rows)
    write(run_dir / 'validation_metrics.json', metrics)
    write(run_dir / 'logs.json', dict(epochs=state['history'], steps=state['steps']))
    # Publish completion last. Throughput is total steady examples per
    # second over the retained intervals (323,360 / steady_seconds
    # for the reported runs, after excluding 10 * 64). Short smoke
    # runs with no steps past ten have no steady-state estimate.
    write(run_dir / 'complete.json', dict(identity_digest=digest(identity), parameters=model.counts,
          **{k:v for k,v in state.items() if k not in ('history','steps')},
          steady_examples_per_second=state['steady_examples']/state['steady_seconds'] if state['steady_seconds'] else None))
    print('Completed:', run_dir)

def main():
    """Resolve command-line settings and check the batch pilot before training.

    Research runs require the same data, source digest, settings, device
    environment and physical batch as the pilot. Smoke runs use two epochs
    and can supply a batch size directly to exercise recovery before pilot.
    """
    p = argparse.ArgumentParser()
    p.add_argument('--config', choices=CONFIGS, default='uniform_low')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--settings')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--stop-after', type=int, help='Stop at this optimizer step after saving (resume verification)')
    a = p.parse_args()
    cfg = settings(a.settings)
    if a.smoke:
        cfg['epochs'] = 2
    batch = a.batch_size or read(OUTPUT / 'pilot.json')['physical_batch']
    if not a.smoke:
        pilot = read(OUTPUT / 'pilot.json')
        assert pilot['settings'] == cfg and pilot['physical_batch'] == batch
        assert pilot['hardware'] == hardware() and pilot['data_digest'] == digest(read(DATA / 'manifest.json'))
        assert pilot['code'] == code_digest(), 'Source changed after pilot; use a new output directory'
    run(a.config, a.seed, cfg, batch, a.smoke, a.stop_after)

if __name__ == '__main__':
    main()
