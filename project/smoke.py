"""Offline CPU tests, then optional real-weight A100 BF16 and resume checks."""
import argparse
import hashlib
import os
import subprocess
import sys
from .common import DATA, OUTPUT, read, write

def frozen_digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode()); h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cpu-only',action='store_true')
    a=p.parse_args()
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
    if a.cpu_only:
        return
    import torch
    from .model import build
    from .runtime import amp, load_checkpoint, seed_all
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Use --cpu-only locally; run full smoke on A100'
    seed_all(42)
    rev=read(DATA/'manifest.json')['model_revision']
    for name in ['head_only','early_only_high','late_only_high','uniform_high']:
        model=build(name,42,rev).cuda().train()
        before=frozen_digest(model)
        params=model.trainable_state()
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01,weight_decay=0)
        ids=torch.tensor([[50281,100,200,50282,50283],[50281,300,50282,50283,50283]],device='cuda')
        mask=(ids!=50283).long()
        for step in range(2):
            opt.zero_grad()
            with amp(torch.device('cuda')):
                loss=torch.nn.functional.cross_entropy(model(ids,mask),torch.tensor([0,1],device='cuda'))
            loss.backward()
            for n,p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(),n
                    if step:
                        assert p.grad.abs().sum()>0,n
            opt.step()
        assert before==frozen_digest(model)
        assert all(not torch.equal(params[n],p) for n,p in model.trainable_state().items())
        model.eval()
        with torch.no_grad(),amp(torch.device('cuda')):
            expected=model(ids,mask).float().cpu()
        weights=model.trainable_state()
        del opt,model
        torch.cuda.empty_cache()
        model=build(name,42,rev).cuda().eval(); model.load_trainable(weights)
        with torch.no_grad(),amp(torch.device('cuda')):
            torch.testing.assert_close(model(ids,mask).float().cpu(),expected,rtol=0,atol=0)
        del model
        torch.cuda.empty_cache()
    # Exercise the actual training loop and cursor, in fresh processes.
    roots=[OUTPUT/'smoke_checks'/'continuous',OUTPUT/'smoke_checks'/'resumed']
    for root in roots:
        assert not root.exists(), f'Smoke output exists; choose fresh PROJECT_OUTPUT: {root}'
    cmd=[sys.executable,'-m','project.train','--smoke','--config','uniform_low','--batch-size','4']
    subprocess.run(cmd,env=dict(os.environ,PROJECT_OUTPUT=str(roots[0])),check=True)
    env=dict(os.environ,PROJECT_OUTPUT=str(roots[1]))
    subprocess.run(cmd+['--stop-after','1'],env=env,check=True)
    subprocess.run(cmd,env=env,check=True)
    states=[load_checkpoint(root/'smoke/uniform_low/seed_42/last.pt') for root in roots]
    for key in states[0]['weights']:
        torch.testing.assert_close(states[0]['weights'][key],states[1]['weights'][key],rtol=0,atol=0)
    assert states[0]['scheduler']==states[1]['scheduler']
    for key in ['step','examples','epoch','next_batch','best_epoch','best_accuracy','history']:
        assert states[0]['state'][key]==states[1]['state'][key],key
    write(OUTPUT/'smoke_checks/passed.json',dict(real_weight_gradient_freeze_reload=True,training_loop_resume=True))
    print('A100 smoke checks passed; these are not research results.')

if __name__=='__main__':
    main()
