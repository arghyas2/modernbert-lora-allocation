"""Launch the placement-by-budget comparison (report §§3.2–3.5, Table 1).

After pilot selects a shared batch size, this command expands names from
common.CONFIGS and requested training seeds into project.train processes.
Each child writes its own run directory, handles recovery and checks for
conflicting settings. Later, evaluate locks the inventory and analyze
pairs records by seed. This launcher does no test evaluation.
"""
import argparse
import subprocess
import sys
from .common import CONFIGS

def main():
    """Run the requested configuration and seed subsets, stopping on failure.

    With no subset specified, three placements times three budgets plus
    the head-only baseline give ten configurations. Seeds 42, 43 and 44
    repeat each one for 30 runs. An optional settings path is passed to
    every child and must agree with the pilot.
    """
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44], choices=[42,43,44])
    p.add_argument('--configs', nargs='+', choices=CONFIGS, default=list(CONFIGS))
    p.add_argument('--settings')
    a = p.parse_args()
    # Within one seed, the head initialization and epoch permutations
    # match across configurations. Varying the seed measures training
    # variability while leaving the split from seed 1729 fixed.
    for seed in a.seeds:
        for name in a.configs:
            cmd = [sys.executable, '-m', 'project.train', '--config', name, '--seed', str(seed)]
            if a.settings:
                cmd += ['--settings', a.settings]
            # A fresh interpreter gives each run its own CUDA allocator and
            # process state. A failed child stops the suite for later recovery.
            subprocess.run(cmd, check=True)

if __name__ == '__main__':
    main()
