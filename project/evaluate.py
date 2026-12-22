"""Score validation-selected checkpoints on the official test split (§3.3).

Run after the intended training matrix is complete. The parent locks an
inventory of completed runs from train, then dispatches a child per run.
Each child reconstructs the base with model.build, restores best.pt and
uses runtime.predict to write test predictions and metrics for analyze.
Keeping test performance out of checkpoint selection avoids choosing
weights that happened to fit these particular test examples.
"""
import argparse
import subprocess
import sys
import torch
from datasets import load_from_disk
from .common import DATA, OUTPUT, digest, read, write
from .model import build
from .runtime import load_checkpoint, predict, hardware, seed_all

def main():
    """Finalize or verify the inventory, then evaluate missing test records.

    The public --finalize option records the current inventory and proceeds
    to scoring. The internal --run option restricts a child to one directory.
    Without finalization an existing matching lock is required. Inconsistent
    protocols or a changed inventory raise AssertionError.
    """
    p = argparse.ArgumentParser()
    p.add_argument('--finalize', action='store_true', help='Lock the completed validation-selected matrix before any test access')
    p.add_argument('--run', help=argparse.SUPPRESS)
    a = p.parse_args()
    runs = sorted((OUTPUT / 'research').glob('*/seed_*/complete.json'))
    assert runs, 'No completed research runs'
    # Lock the path and full saved identity of each completed run. The
    # protocol omits configuration name and seed so these may differ, but
    # data, settings, source digest and hardware must agree across runs.
    inventory = {str(x.parent.relative_to(OUTPUT)): digest(read(x.parent / 'config.json')) for x in runs}
    protocols = {digest(read(x.parent / 'config.json')['protocol']) for x in runs}
    assert len(protocols) == 1, 'Cannot combine different protocols'
    lock = OUTPUT / 'final_protocol.json'
    # This freezes whatever is complete, even a subset. The operator
    # decides when all intended runs (30 in the report) are present.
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
        # The metrics file is written last. A completed pair of exports
        # can be reused without loading the model or scoring again.
        if (run / 'test_metrics.json').exists():
            assert (run / 'test_predictions.json').exists()
            return
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        # best.pt holds the earliest highest-validation-accuracy epoch.
        # last.pt tracks training progress and can contain different weights.
        ck = load_checkpoint(run / 'best.pt')
        identity = ck['identity']
        # Compare the checkpoint to the locked config and local manifest.
        # These are saved identities. Unlike train, this path does not
        # recompute the current source digest against the historical one.
        assert digest(identity) == inventory[str(run.relative_to(OUTPUT))]
        assert identity['protocol']['data'] == read(DATA / 'manifest.json')
        seed_all(identity['seed'])
        # Frozen tensors were omitted from the checkpoint. Recreate them
        # from the recorded revision before loading the head and adapters.
        model = build(identity['name'], identity['seed'], identity['protocol']['data']['model_revision']).cuda()
        model.load_trainable(ck['weights'])
        # Use the stored class order and pilot batch size. The resulting
        # 7,600 article records support paired comparisons across models.
        ds = load_from_disk(DATA / 'tokenized')['test']
        metrics, rows = predict(model, ds, identity['protocol']['physical_batch'], torch.device('cuda'), identity['protocol']['data']['classes'])
        write(run / 'test_predictions.json', rows)
        write(run / 'test_environment.json', hardware())
        write(run / 'test_metrics.json', metrics)
        return
    # Each fresh child checks the lock again before touching its run.
    for x in runs:
        subprocess.run([sys.executable,'-m','project.evaluate','--run',str(x.parent)], check=True)

if __name__ == '__main__':
    main()
