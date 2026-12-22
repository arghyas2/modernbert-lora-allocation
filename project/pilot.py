"""Choose one physical batch size before the research suite (report §3.4).

After preparation and smoke checks, probe the baseline and three high-budget
placements using synthetic full-length batches. model.build uses the pinned
encoder revision. runtime supplies precision, timing and environment details.
The parent saves attempts and a shared pilot.json under common.OUTPUT for
train to verify. Pilot timing and losses are outside the reported runs.
"""
import argparse
import subprocess
import sys
import torch
from .common import DATA, OUTPUT, CONFIGS, settings, read, write, digest, code_digest
from .model import build
from .runtime import hardware, amp, seed_all, now

def trial(name, batch):
    """Exercise a candidate batch on the GPU in a disposable child process.

    Args:
        name: Configuration key determining which layers require gradients.
        batch: Number of full 256-token examples processed together.

    Prints elapsed seconds and peak reserved bytes. Raises RuntimeError
    if reserved memory reaches the 85% threshold. GPU allocation can also
    fail before the threshold check.
    """
    seed_all(42)
    model = build(name, 42, read(DATA / 'manifest.json')['model_revision']).cuda().train()
    # This is a memory probe. One AdamW group suffices to allocate
    # optimizer state, whereas train sets separate research rates.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    # [batch, 256] uses one repeated token and no padding. An all-ones
    # mask forces the full sequence to participate. The cycling labels
    # below just provide valid class IDs for a real backward pass.
    ids = torch.full((batch,256), 100, device='cuda', dtype=torch.long)
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    start = now()
    # Repeated updates exercise gradient buffers, AdamW state and the
    # CUDA cache beyond first use. No trial weights are kept.
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        with amp(torch.device('cuda')):
            loss = torch.nn.functional.cross_entropy(model(ids,mask), torch.arange(batch,device='cuda') % 4)
        loss.backward(); opt.step()
    print(dict(name=name, batch=batch, seconds=now()-start, peak=torch.cuda.max_memory_reserved()))
    # Leave 15% headroom for validation and allocator variation.
    if torch.cuda.max_memory_reserved() >= 0.85 * torch.cuda.get_device_properties(0).total_memory:
        raise RuntimeError('PILOT_HEADROOM_EXCEEDED')

def main():
    """Run a single requested trial or find the largest shared candidate.

    The parent reads optional settings and the data manifest. It reuses
    a pilot only when the metadata match. Otherwise a fresh output tree
    is needed. Each attempt records return status and captured output
    so failures can be diagnosed independently of training.
    """
    p = argparse.ArgumentParser()
    p.add_argument('--settings')
    p.add_argument('--trial', choices=CONFIGS)
    p.add_argument('--batch-size', type=int)
    a = p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if a.trial:
        trial(a.trial,a.batch_size)
        return
    cfg = settings(a.settings)
    metadata = dict(settings=cfg, hardware=hardware(), data_digest=digest(read(DATA / 'manifest.json')), code=code_digest())
    path = OUTPUT / 'pilot.json'
    if path.exists():
        old = read(path)
        assert all(old[k] == v for k,v in metadata.items()), 'Pilot conflict: use a fresh PROJECT_OUTPUT'
        print('Reusing pilot:', old)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    attempts = []
    # Each candidate divides 64 exactly, so train can accumulate a whole
    # number of microbatches per full update if memory requires it.
    for batch in [64,32,16,8,4,2,1]:
        success = True
        # Equal parameter counts need not give equal activation memory.
        # Require one candidate to fit all these placements. Repeating
        # each probe in a fresh process isolates allocator state.
        for name in ['early_only_high','uniform_high','late_only_high','head_only']:
            proc = subprocess.run([sys.executable,'-m','project.pilot','--trial',name,'--batch-size',str(batch)], capture_output=True, text=True)
            attempts.append(dict(batch=batch,name=name,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
            write(OUTPUT / 'pilot_attempts.json', attempts)
            if proc.returncode:
                # Only OOM/headroom failures justify reducing batch size.
                if 'out of memory' not in proc.stderr.lower() and 'PILOT_HEADROOM_EXCEEDED' not in proc.stderr:
                    raise RuntimeError(proc.stderr)
                success = False
                break
        if success:
            # The archived A100 pilot accepted 64. Record the actual choice
            # so every subsequent run uses the same physical batch size.
            write(path,dict(**metadata,physical_batch=batch))
            print('Selected physical batch:',batch)
            return
    raise RuntimeError('No pilot batch fits; inspect pilot_attempts.json')

if __name__ == '__main__':
    main()
