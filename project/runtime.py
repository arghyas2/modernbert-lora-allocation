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
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])
    if s['cuda']:
        torch.cuda.set_rng_state_all(s['cuda'])

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def now():
    sync()
    return time.perf_counter()

def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()

def hardware():
    return dict(platform=platform.platform(), python=platform.python_version(),
                versions={x: importlib.metadata.version(x) for x in ['torch','transformers','datasets','numpy','scikit-learn']},
                cuda=torch.version.cuda, deterministic_algorithms=True, tf32=False, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
                driver=subprocess.getoutput('nvidia-smi --query-gpu=driver_version --format=csv,noheader') if torch.cuda.is_available() else None)

def loader(dataset, batch, seed=0, epoch=0, shuffle=False):
    # Explicit generator makes the permutation independent of model construction/RNG.
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch * 100003)).tolist() if shuffle else list(range(len(dataset)))
    ds = dataset.select(order).select_columns(['input_ids', 'attention_mask', 'labels'])
    collate = DataCollatorWithPadding(AutoTokenizer.from_pretrained(DATA / 'tokenizer'), pad_to_multiple_of=8)
    return DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), pin_memory=torch.cuda.is_available())

def save_checkpoint(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def load_checkpoint(path):
    # Only load checkpoints created by this project (pickle includes RNG state).
    return torch.load(path, map_location='cpu', weights_only=False)

@torch.no_grad()
def predict(model, dataset, batch, device, classes):
    model.eval()
    probabilities = []
    for item in loader(dataset, batch):
        item.pop('labels')
        with amp(device):
            logits = model(**{k:v.to(device) for k,v in item.items()})
        probabilities.extend(logits.float().softmax(-1).cpu().tolist())
    predicted = np.argmax(probabilities, axis=1)
    labels = np.asarray(dataset['labels'])
    metrics = dict(accuracy=accuracy_score(labels, predicted), macro_f1=f1_score(labels, predicted, average='macro'),
                   per_class=classification_report(labels, predicted, labels=list(range(4)), target_names=classes, output_dict=True, zero_division=0))
    rows = [dict(example_id=int(i), true_label=int(y), predicted_label=int(p), probabilities=prob, token_length=int(length))
            for i,y,p,prob,length in zip(dataset['example_id'], labels, predicted, probabilities, dataset['token_length'])]
    return metrics, rows
