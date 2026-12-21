"""One fresh subprocess per experiment; train handles resume and conflict checks."""
import argparse
import subprocess
import sys
from .common import CONFIGS

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44], choices=[42,43,44])
    p.add_argument('--configs', nargs='+', choices=CONFIGS, default=list(CONFIGS))
    p.add_argument('--settings')
    a = p.parse_args()
    for seed in a.seeds:
        for name in a.configs:
            cmd = [sys.executable, '-m', 'project.train', '--config', name, '--seed', str(seed)]
            if a.settings:
                cmd += ['--settings', a.settings]
            subprocess.run(cmd, check=True)

if __name__ == '__main__':
    main()
