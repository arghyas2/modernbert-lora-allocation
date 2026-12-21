"""Find one safe physical batch using worst-length inputs across placements."""
import argparse
import subprocess
import sys
import torch
from .common import DATA, OUTPUT, CONFIGS, settings, read, write, digest, code_digest
from .model import build
from .runtime import hardware, amp, seed_all, now

def trial(name, batch):
    seed_all(42)
    model = build(name, 42, read(DATA / 'manifest.json')['model_revision']).cuda().train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    ids = torch.full((batch,256), 100, device='cuda', dtype=torch.long)
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    start = now()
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
    for batch in [64,32,16,8,4,2,1]:
        success = True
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
            write(path,dict(**metadata,physical_batch=batch))
            print('Selected physical batch:',batch)
            return
    raise RuntimeError('No pilot batch fits; inspect pilot_attempts.json')

if __name__ == '__main__':
    main()
