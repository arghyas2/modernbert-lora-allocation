"""Define the shared experiment and identify its artifacts (report §§3.1–3.4).

Imported by the pipeline before any run. Environment variables locate prepared
data and outputs. model and run_suite use the rank pairs in Table 1, while
pilot and train use the settings in Table 2. The JSON helpers let stages
exchange manifests, configurations and results. Their digests let later
stages check whether records describe the same experiment.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('PROJECT_DATA', ROOT / 'data'))
OUTPUT = Path(os.environ.get('PROJECT_OUTPUT', ROOT / 'outputs'))
MODEL = 'answerdotai/ModernBERT-base'
DATASET = 'fancyzhx/ag_news'
# Each pair gives the rank on layers 0–10 and 11–21 respectively.
# Zero leaves a projection intact. With both halves at zero, only the
# classifier learns, measuring how useful the frozen features already are.
CONFIGS = {'head_only': (0, 0)}
# Doubling rank doubles the adapter budget. At each budget, 22 layers
# at rank r cost as much as 11 at rank 2r. The uniform comparison thus
# changes both coverage and rank per layer (report §6).
for budget, r in [('low', 1), ('medium', 2), ('high', 4)]:
    CONFIGS.update({f'uniform_{budget}': (r, r), f'early_only_{budget}': (2*r, 0), f'late_only_{budget}': (0, 2*r)})
DEFAULTS = dict(epochs=3, effective_batch=64, adapter_lr=1e-4, classifier_lr=1e-3,
                weight_decay=0.01, warmup=0.06, clip=1.0, max_length=256,
                precision='bf16', attention='sdpa', gradient_checkpointing=False,
                checkpoint_steps=200)

def read(path):
    """Decode one artifact.

    Args:
        path: String or Path pointing to a JSON file.

    Returns:
        The stored Python value, typically a manifest dict or list of rows.
    """
    return json.loads(Path(path).read_text())

def write(path, obj):
    """Publish a complete JSON artifact in one filesystem replacement.

    Args:
        path: Destination string or Path. Missing parents are created.
        obj: JSON-serializable value, such as a run identity or metrics dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers see the previous file until serialization succeeds. Writers
    # sharing the same temporary name still need coordination (see train).
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)

def digest(obj):
    """Fingerprint a JSON value independently of dictionary insertion order.

    Args:
        obj: JSON-serializable record. List order still matters for split IDs.

    Returns:
        Hexadecimal SHA-256 digest of the sorted-key JSON representation.
    """
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def code_digest():
    """Identify the exact project source used by the pilot and training runs.

    Returns:
        A digest of file names and decoded text for project/*.py, including
        this module, comments and docstrings. Tests outside project are excluded.
        Even a documentation edit changes the protocol. Keep the original
        source to resume historical runs and use fresh outputs for new versions.
    """
    return digest({p.name: p.read_text() for p in sorted((ROOT / 'project').glob('*.py'))})

def adapter_count(name):
    """Count trainable LoRA entries using Equation (3).

    Args:
        name: Configuration key specifying two nonnegative ranks.

    Returns:
        Number of adapter scalars, excluding the 3,076 classifier parameters.
        The low, medium and high totals are 67,584, 135,168 and 270,336.
        Adding the head gives 70,660, 138,244 and 273,412 respectively.
    """
    # At rank r, A contributes 768r and B contributes 2,304r. Multiply
    # 3,072 by the sum of ranks over 11 layers in each half.
    return 11 * sum(CONFIGS[name]) * (768 + 2304)

def settings(path=None):
    """Merge optional experiment overrides while enforcing fixed choices.

    Args:
        path: Optional path to a JSON object with keys from DEFAULTS.

    Returns:
        A fresh settings dict. Changing it for smoke checks leaves DEFAULTS intact.

    Raises:
        ValueError: An override key is unknown.
        AssertionError: A fixed setting changed or the epoch count is invalid.
    """
    result = dict(DEFAULTS)
    if path:
        overrides = read(path)
        if set(overrides) - set(result):
            raise ValueError('Unknown settings: ' + str(set(overrides) - set(result)))
        result.update(overrides)
    # The loader can change physical batch size, but the update target and
    # the token limit used during preprocessing stay fixed across the suite.
    assert result['effective_batch'] == 64 and result['max_length'] == 256
    assert result['attention'] == 'sdpa' and result['precision'] == 'bf16'
    assert result['epochs'] > 0 and not result['gradient_checkpointing']
    return result
