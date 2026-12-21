"""Standard fused-QKV LoRA; frozen prefixes naturally build no autograd graph."""
import math
import torch
from torch import nn
from transformers import AutoModel
from .common import CONFIGS, MODEL, adapter_count

class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = 2 * rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * (self.alpha / self.rank)

def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)

class Classifier(nn.Module):
    def __init__(self, encoder, name, seed, strict=True):
        super().__init__()
        self.encoder = encoder
        encoder.requires_grad_(False)
        layers = encoder.layers
        hidden = encoder.config.hidden_size
        if strict:
            assert len(layers) == 22 and hidden == 768
        # fork_rng prevents construction from perturbing the training RNG stream.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            self.head = nn.Linear(hidden, 4, bias=True)
        early, late = CONFIGS[name]
        for i, layer in enumerate(layers):
            base = layer.attn.Wqkv
            assert isinstance(base, nn.Linear)
            assert (base.in_features, base.out_features) == (hidden, 3 * hidden)
            rank = early if i < len(layers)//2 else late
            if rank:
                with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                    torch.manual_seed(seed * 1000 + i)
                    layer.attn.Wqkv = LoRALinear(base, rank)
        self.name = name
        self.counts = {'adapter': sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and n.startswith('encoder.')),
                       'classifier': sum(p.numel() for p in self.head.parameters())}
        self.counts['total'] = sum(self.counts.values())
        assert self.counts['total'] < 1_000_000
        if strict:
            assert self.counts['adapter'] == adapter_count(name)
            assert self.counts['classifier'] == 3076

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(mean_pool(hidden, attention_mask))

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        assert set(state) == expected
        self.load_state_dict(state, strict=False)

def build(name, seed, revision):
    encoder = AutoModel.from_pretrained(MODEL, revision=revision, attn_implementation='sdpa', reference_compile=False)
    encoder.gradient_checkpointing_disable()
    return Classifier(encoder, name, seed)
