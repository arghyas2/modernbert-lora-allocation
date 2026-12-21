"""Shared immutable protocol and atomic artifacts."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('PROJECT_DATA', ROOT / 'data'))
OUTPUT = Path(os.environ.get('PROJECT_OUTPUT', ROOT / 'outputs'))
MODEL = 'answerdotai/ModernBERT-base'
DATASET = 'fancyzhx/ag_news'
CONFIGS = {'head_only': (0, 0)}
for budget, r in [('low', 1), ('medium', 2), ('high', 4)]:
    CONFIGS.update({f'uniform_{budget}': (r, r), f'early_only_{budget}': (2*r, 0), f'late_only_{budget}': (0, 2*r)})
DEFAULTS = dict(epochs=3, effective_batch=64, adapter_lr=1e-4, classifier_lr=1e-3,
                weight_decay=0.01, warmup=0.06, clip=1.0, max_length=256,
                precision='bf16', attention='sdpa', gradient_checkpointing=False,
                checkpoint_steps=200)

def read(path):
    return json.loads(Path(path).read_text())

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def code_digest():
    return digest({p.name: p.read_text() for p in sorted((ROOT / 'project').glob('*.py'))})

def adapter_count(name):
    return 11 * sum(CONFIGS[name]) * (768 + 2304)

def settings(path=None):
    result = dict(DEFAULTS)
    if path:
        overrides = read(path)
        if set(overrides) - set(result):
            raise ValueError('Unknown settings: ' + str(set(overrides) - set(result)))
        result.update(overrides)
    assert result['effective_batch'] == 64 and result['max_length'] == 256
    assert result['attention'] == 'sdpa' and result['precision'] == 'bf16'
    assert result['epochs'] > 0 and not result['gradient_checkpointing']
    return result
