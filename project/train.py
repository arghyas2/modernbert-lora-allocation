"""Single-process training with transactional, optimizer-step resume."""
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
    assert _test_cpu or torch.cuda.is_available(), 'Research training requires a CUDA GPU'
    assert _test_cpu or torch.cuda.is_bf16_supported(), 'BF16 is required'
    assert batch > 0 and cfg['effective_batch'] % batch == 0
    assert not _test_cpu or smoke, 'CPU mode is only for isolated correctness tests'
    device = torch.device('cpu' if _test_cpu else 'cuda')
    manifest = read(DATA / 'manifest.json')
    protocol = dict(settings=cfg, physical_batch=batch, data=manifest, code=code_digest(), hardware=hardware())
    identity = dict(protocol=protocol, name=name, seed=seed, smoke=smoke)
    run_dir = OUTPUT / ('smoke' if smoke else 'research') / name / f'seed_{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    # OS lock is released automatically after crash; no stale lock cleanup required.
    lock = open(run_dir / '.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config_path = run_dir / 'config.json'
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
    groups = [dict(params=list(model.head.parameters()), lr=cfg['classifier_lr'])]
    adapters = [p for n,p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')]
    if adapters:
        groups.append(dict(params=adapters, lr=cfg['adapter_lr']))
    opt = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    accum = cfg['effective_batch'] // batch
    n_batches = math.ceil(len(train) / batch)
    per_epoch = math.ceil(n_batches / accum)
    total_steps = per_epoch * cfg['epochs']
    scheduler = get_linear_schedule_with_warmup(opt, math.ceil(total_steps * cfg['warmup']), total_steps)
    state = dict(epoch=0, next_batch=0, step=0, examples=0, best_accuracy=-1., best_epoch=None,
                 train_seconds=0., wall_seconds=0., steady_seconds=0., steady_examples=0,
                 peak_allocated=0, peak_reserved=0, history=[], steps=[])
    last_path = run_dir / 'last.pt'
    if last_path.exists():
        ck = load_checkpoint(last_path)
        assert ck['identity'] == identity
        model.load_trainable(ck['weights'])
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        state = ck['state']
        restore_rng(ck['rng'])
    session_start = now()
    previous_wall = state['wall_seconds']
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    def checkpoint(path):
        state['wall_seconds'] = previous_wall + now() - session_start
        save_checkpoint(path, dict(identity=identity, weights=model.trainable_state(), optimizer=opt.state_dict(),
                                   scheduler=scheduler.state_dict(), rng=rng_state(), state=state))

    for epoch in range(state['epoch'], cfg['epochs']):
        model.train()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        batches = loader(train, batch, seed, epoch, shuffle=True)
        opt.zero_grad(set_to_none=True)
        step_start = now()
        group_loss = 0.
        group_seen = 0
        # Loader generator is isolated; skipped batches do not consume training RNG.
        for bi, item in enumerate(batches):
            if epoch == state['epoch'] and bi < state['next_batch']:
                step_start = now()
                continue
            if bi % accum == 0:
                group_loss = 0.
                group_seen = 0
            start_index = (bi // accum) * accum * batch
            group_size = min(cfg['effective_batch'], len(train) - start_index)
            item = {k:v.to(device, non_blocking=True) for k,v in item.items()}
            labels = item.pop('labels')
            with amp(device):
                loss_sum = torch.nn.functional.cross_entropy(model(**item), labels, reduction='sum')
                loss = loss_sum / group_size
            loss.backward()
            group_loss += loss_sum.detach().float().item()
            group_seen += len(labels)
            if (bi + 1) % accum == 0 or bi + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['clip'])
                opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
                elapsed = now() - step_start
                state['step'] += 1
                state['examples'] += group_seen
                state['train_seconds'] += elapsed
                if state['step'] > 10:
                    state['steady_seconds'] += elapsed
                    state['steady_examples'] += group_seen
                if device.type == 'cuda':
                    state['peak_allocated'] = max(state['peak_allocated'], torch.cuda.max_memory_allocated())
                    state['peak_reserved'] = max(state['peak_reserved'], torch.cuda.max_memory_reserved())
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
        metrics, rows = predict(model, val, batch, device, manifest['classes'])
        print(f"{name} seed={seed}: epoch {epoch+1}/{cfg['epochs']}, validation accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}", flush=True)
        state['history'].append(dict(epoch=epoch+1, step=state['step'], **metrics))
        if metrics['accuracy'] > state['best_accuracy']:
            state['best_accuracy'] = metrics['accuracy']
            state['best_epoch'] = epoch+1
            # This checkpoint is inference-only. last.pt contains the resumable transaction.
            save_checkpoint(run_dir / 'best.pt', dict(identity=identity, weights=model.trainable_state(), epoch=epoch+1))
        state['epoch'] = epoch+1
        state['next_batch'] = 0
        checkpoint(last_path)
        write(run_dir / 'logs.json', dict(epochs=state['history'], steps=state['steps']))
    assert state['step'] == total_steps
    assert state['examples'] == len(train) * cfg['epochs']
    # Finish timing before final best-checkpoint prediction export.
    state['wall_seconds'] = previous_wall + now() - session_start
    best = load_checkpoint(run_dir / 'best.pt')
    model.load_trainable(best['weights'])
    metrics, rows = predict(model, val, batch, device, manifest['classes'])
    write(run_dir / 'validation_predictions.json', rows)
    write(run_dir / 'validation_metrics.json', metrics)
    write(run_dir / 'logs.json', dict(epochs=state['history'], steps=state['steps']))
    write(run_dir / 'complete.json', dict(identity_digest=digest(identity), parameters=model.counts,
          **{k:v for k,v in state.items() if k not in ('history','steps')},
          steady_examples_per_second=state['steady_examples']/state['steady_seconds'] if state['steady_seconds'] else None))
    print('Completed:', run_dir)

def main():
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
