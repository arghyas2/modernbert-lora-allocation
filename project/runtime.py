"""Share batching, reproducibility, timing and prediction code (report §§3.3–3.5).

train and evaluate pass prepared splits and a model.Classifier here to
obtain metrics and per-article records for analyze. pilot and smoke share
the device and precision helpers. The RNG and checkpoint utilities let
train restart at an optimizer boundary with the same random streams.
"""
import contextlib
import os
import platform
import random
import subprocess
import time
import importlib.metadata
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, AutoTokenizer
from .common import DATA, write

def seed_all(seed):
    """Initialize process-wide random generators and numerical settings.

    Args:
        seed: Integer training seed for Python, NumPy and PyTorch.

    Requests deterministic algorithms and disables reduced-precision TF32
    paths. These controls do not ensure identical results across different
    devices, kernels or library versions.
    """
    # Some deterministic CUDA matrix products need a cuBLAS workspace
    # setting. An existing environment choice takes precedence.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def rng_state():
    """Capture the current positions in the random number streams.

    Returns:
        Dict of Python, NumPy, PyTorch CPU and per-GPU generator states.
        A seed alone would restart each stream at its beginning.
    """
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(s):
    """Restore global generators after rebuilding objects for a resumed run.

    Args:
        s: Snapshot from rng_state with compatible device states.
    """
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])
    if s['cuda']:
        torch.cuda.set_rng_state_all(s['cuda'])

def sync():
    """Wait for queued work on the current CUDA device when available."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def now():
    """Read a clock after the GPU has finished its queued operations.

    Returns:
        Monotonic time in seconds. Subtract two readings to include actual
        GPU execution. CPU calls can otherwise return after queuing work.
    """
    sync()
    return time.perf_counter()

def amp(device):
    """Select automatic mixed precision for the current forward pass.

    Args:
        device: torch.device used by the caller.

    Returns:
        A context manager. CUDA autocast runs eligible operations such
        as matrix products in BF16 while allowing other operations to stay
        in FP32. The stored model parameters remain FP32. CPU checks use
        a context that leaves precision unchanged.
    """
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()

def hardware():
    """Describe the environment recorded in the experiment protocol.

    Returns:
        Dict of platform, package versions and GPU details. The deterministic
        and TF32 fields declare the protocol settings applied by seed_all,
        rather than reading back the current process flags.
    """
    return dict(platform=platform.platform(), python=platform.python_version(),
                versions={x: importlib.metadata.version(x) for x in ['torch','transformers','datasets','numpy','scikit-learn']},
                cuda=torch.version.cuda, deterministic_algorithms=True, tf32=False, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
                driver=subprocess.getoutput('nvidia-smi --query-gpu=driver_version --format=csv,noheader') if torch.cuda.is_available() else None)

def loader(dataset, batch, seed=0, epoch=0, shuffle=False):
    """Build a reproducible sequence of dynamically padded batches.

    Args:
        dataset: Prepared Hugging Face split with token IDs, masks and labels.
        batch: Maximum physical batch size in articles.
        seed: Integer training seed used for independent generators.
        epoch: Zero-based epoch number for the training permutation.
        shuffle: Permute training rows. Leave false to align predictions
            with saved article metadata in validation and test order.

    Returns:
        DataLoader yielding dictionaries of integer tensors. For N articles
        padded to T tokens, input_ids and attention_mask have shape [N, T]
        and labels has shape [N]. The final batch may be smaller.
    """
    # Explicit generator makes the permutation independent of model construction/RNG.
    # The epoch offset changes the shuffle each pass. Recreating the
    # order from (seed, epoch) also lets train skip already consumed rows.
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch * 100003)).tolist() if shuffle else list(range(len(dataset)))
    # Metadata such as the original length stays on the source dataset.
    # Only model inputs and targets need to be collated and transferred.
    ds = dataset.select(order).select_columns(['input_ids', 'attention_mask', 'labels'])
    # Round the longest sequence in each batch up to a multiple of eight
    # (e.g. 69 -> 72). This can improve GPU matrix-kernel alignment while
    # avoiding padding every article to 256. Mask zeros identify padding.
    collate = DataCollatorWithPadding(AutoTokenizer.from_pretrained(DATA / 'tokenizer'), pad_to_multiple_of=8)
    # A separate generator isolates loader bookkeeping from model RNG.
    # Pinned CPU memory supports nonblocking host-to-GPU transfers.
    return DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), pin_memory=torch.cuda.is_available())

def save_checkpoint(path, obj):
    """Replace a checkpoint only after writing its complete payload.

    Args:
        path: Destination Path in an existing run directory.
        obj: Serializable dictionary for inference or full training recovery.
    """
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def load_checkpoint(path):
    """Read a trusted project checkpoint into host memory.

    Args:
        path: Path to a file produced by save_checkpoint.

    Returns:
        Saved dictionary with tensors mapped to CPU. Full recovery includes
        Python and NumPy state beyond the model's tensors.
    """
    # Only load checkpoints created by this project (pickle includes RNG state).
    return torch.load(path, map_location='cpu', weights_only=False)

@torch.no_grad()
def predict(model, dataset, batch, device, classes):
    """Score a split in its original order without recording gradients.

    Args:
        model: Classifier on device. Left in evaluation mode on return.
        dataset: Prepared validation or test split with labels and metadata.
        batch: Maximum examples per inference batch.
        device: torch.device receiving each batch of inputs.
        classes: Four class names ordered by integer label ID.

    Returns:
        Pair of a metrics dictionary and one prediction record per article.
        Scores are fractions. Records preserve IDs, true and predicted
        labels, all four probabilities and the pre-truncation length.
    """
    # eval changes training-dependent modules such as dropout. The
    # no_grad decorator separately avoids storing the backward graph.
    # train must call model.train() again before the next epoch.
    model.eval()
    probabilities = []
    for item in loader(dataset, batch):
        item.pop('labels')
        with amp(device):
            logits = model(**{k:v.to(device) for k,v in item.items()})
        # For one row of logits z, class k gets exp(z[k])/sum_j exp(z[j]).
        # Compute in FP32 over the last axis so each article's four values
        # sum to one (up to rounding), independently of its batch mates.
        probabilities.extend(logits.float().softmax(-1).cpu().tolist())
    # argmax along the class axis turns [articles, 4] into one label
    # per article. The maximum probability is the model's confidence.
    predicted = np.argmax(probabilities, axis=1)
    labels = np.asarray(dataset['labels'])
    # Accuracy is the fraction of correct labels. For each class, TP
    # counts true positives, FP false positives and FN false negatives.
    # Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 is their
    # harmonic mean, 2TP/(2TP+FP+FN). Support counts true class members.
    # Macro-F1 averages class F1 scores equally. The detailed report uses
    # zero for undefined ratios. All four classes occur in the full splits.
    metrics = dict(accuracy=accuracy_score(labels, predicted), macro_f1=f1_score(labels, predicted, average='macro'),
                   per_class=classification_report(labels, predicted, labels=list(range(4)), target_names=classes, output_dict=True, zero_division=0))
    # Pair by position here because loader preserved order. Later, analyze
    # joins comparisons by example_id to tolerate different file orders.
    rows = [dict(example_id=int(i), true_label=int(y), predicted_label=int(p), probabilities=prob, token_length=int(length))
            for i,y,p,prob,length in zip(dataset['example_id'], labels, predicted, probabilities, dataset['token_length'])]
    return metrics, rows
