"""Explicit protocol lock and independent final test evaluation."""
import argparse
import subprocess
import sys
import torch
from datasets import load_from_disk
from .common import DATA, OUTPUT, digest, read, write
from .model import build
from .runtime import load_checkpoint, predict, hardware, seed_all

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--finalize', action='store_true', help='Lock the completed validation-selected matrix before any test access')
    p.add_argument('--run', help=argparse.SUPPRESS)
    a = p.parse_args()
    runs = sorted((OUTPUT / 'research').glob('*/seed_*/complete.json'))
    assert runs, 'No completed research runs'
    inventory = {str(x.parent.relative_to(OUTPUT)): digest(read(x.parent / 'config.json')) for x in runs}
    protocols = {digest(read(x.parent / 'config.json')['protocol']) for x in runs}
    assert len(protocols) == 1, 'Cannot combine different protocols'
    lock = OUTPUT / 'final_protocol.json'
    if a.finalize:
        if lock.exists():
            assert read(lock) == inventory, 'Final protocol already locked to a different run inventory'
        else:
            write(lock, inventory)
    assert lock.exists(), 'Finalize protocol with: python -m project.evaluate --finalize'
    assert read(lock) == inventory, 'Run inventory changed after test protocol lock'
    if a.run:
        from pathlib import Path
        run = Path(a.run)
        assert str(run.relative_to(OUTPUT)) in inventory
        if (run / 'test_metrics.json').exists():
            assert (run / 'test_predictions.json').exists()
            return
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ck = load_checkpoint(run / 'best.pt')
        identity = ck['identity']
        assert digest(identity) == inventory[str(run.relative_to(OUTPUT))]
        assert identity['protocol']['data'] == read(DATA / 'manifest.json')
        seed_all(identity['seed'])
        model = build(identity['name'], identity['seed'], identity['protocol']['data']['model_revision']).cuda()
        model.load_trainable(ck['weights'])
        ds = load_from_disk(DATA / 'tokenized')['test']
        metrics, rows = predict(model, ds, identity['protocol']['physical_batch'], torch.device('cuda'), identity['protocol']['data']['classes'])
        write(run / 'test_predictions.json', rows)
        write(run / 'test_environment.json', hardware())
        write(run / 'test_metrics.json', metrics)
        return
    for x in runs:
        subprocess.run([sys.executable,'-m','project.evaluate','--run',str(x.parent)], check=True)

if __name__ == '__main__':
    main()
