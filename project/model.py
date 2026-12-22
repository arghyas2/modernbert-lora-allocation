"""Adapt selected ModernBERT attention projections for AG News (report §§3.1–3.3).

An encoder-only Transformer builds a contextual vector for each input token
using surrounding tokens in both directions. We need one article label, so
we average these vectors and classify the result. There is no decoder or
next-token generation step.

pilot, smoke, train and evaluate call build with a configuration from common,
a training seed and the pinned model revision. The resulting classifier maps
token IDs and masks to logits. runtime.predict turns these scores into class
probabilities. Tests can supply a small encoder directly to Classifier.
"""
import math
import torch
from torch import nn
from transformers import AutoModel
from .common import CONFIGS, MODEL, adapter_count

class LoRALinear(nn.Module):
    """Add a low-rank change to a frozen linear projection (Equation 2).

    Let D be the input width, F the output width and r the adapter rank.
    The frozen weight W has shape [F, D]. A of shape [r, D] maps each input
    to r coordinates, and B of shape [F, r] maps them back to the output
    space. Their product BA has shape [F, D] but rank at most r, since every
    output of the update lies in the span of the r columns of B.
    For fused QKV, W is [2304, 768], A is [r, 768] and B is [2304, r].

    For one column input x, let g be the column gradient of the scalar
    loss L with respect to output y, and let c = alpha/r. The chain rule
    gives dL/dB = c * g @ (A @ x).T and dL/dA = c * (B.T @ g) @ x.T.
    These outer products have exactly the shapes of B and A. Autograd
    sums contributions from every use of the same weights.
    """
    def __init__(self, base, rank):
        """Register trainable factors alongside the original projection.

        Args:
            base: nn.Linear already frozen by Classifier, including any bias.
            rank: Positive integer bottleneck width. Rank zero skips this wrapper.
        """
        super().__init__()
        self.base = base
        self.rank = rank
        # Taking alpha = 2r keeps alpha/r = 2 as rank varies. This fixes
        # the explicit multiplier, without guaranteeing equal update norms.
        self.alpha = 2 * rank
        # nn.Parameter registers each factor with the module and defaults
        # to requires_grad=True. The optimizer can discover both by name.
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        # This Kaiming-uniform setting scales A's random entries with
        # input width D (bounds ±1/sqrt(D)). B starts at zero, so BA = 0
        # and the first forward pass preserves the pretrained projection.
        # B can learn from nonzero Ax immediately. The gradient reaching A
        # contains B.T and starts at zero. Zeroing both would stall both.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        """Compute the base output plus an undropped LoRA correction.

        Args:
            x: Floating tensor [..., D]. Leading axes may index articles and
                tokens, or tokens packed together by the encoder.

        Returns:
            Tensor [..., F] with the same leading dimensions as x.
        """
        # For a column x, y = Wx + (alpha/r) BAx, plus any frozen bias.
        # PyTorch stores vectors as rows. Transposing the column expression
        # reverses the product, (BAx).T = x.T @ A.T @ B.T. Here x already
        # contains rows. Each @ contracts matching inner dimensions.
        # [..., D] @ [D, r] -> [..., r] then @ [r, F] -> [..., F].
        # The scalar multiplies every entry before addition to base(x).
        # This avoids forming a dense F-by-D update for every forward pass.
        return self.base(x) + (x @ self.A.T @ self.B.T) * (self.alpha / self.rank)

def mean_pool(hidden, mask):
    """Average the unmasked token vectors separately for each article.

    Args:
        hidden: Float tensor [N, T, D] for N articles, T padded positions
            and D hidden features.
        mask: Binary attention mask [N, T]. Ones include special tokens
            that the tokenizer marks as valid. Zeros mark padding.

    Returns:
        Float tensor [N, D]. An entirely masked row gives a zero vector
        for finite hidden states.
    """
    # [N, T, 1] broadcasts one weight across all D features. Masking
    # attention alone does not ensure that padded output vectors are zero.
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    # Summing over tokens gives [N, D] and counts [N, 1]. Divide every
    # feature by its article's count so extra batch padding cannot dilute
    # short articles. The clamp prevents division by zero.
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)

class Classifier(nn.Module):
    """Combine a frozen encoder, optional QKV adapters and a trainable head.

    Freezing prevents gradients accumulating on the original weights. It
    still permits derivatives with respect to a layer's input. For late-only
    placement, neither the input IDs nor the frozen prefix parameters need
    gradients, so autograd need not record those first 11 layers. With an
    early adapter, later frozen layers must carry gradients back to it.
    Wrapping that suffix in no_grad would break the chain rule.

    All placements execute the full forward pass. The different backward
    paths can change activation storage and training time at equal parameter
    counts, consistent with §4.4. They do not explain the accuracy ranking
    on their own.
    """
    def __init__(self, encoder, name, seed, strict=True):
        """Freeze the supplied encoder in place and install the chosen adapters.

        Args:
            encoder: ModernBERT module exposing layers and config.hidden_size.
            name: Key in CONFIGS giving the early and late ranks.
            seed: Integer training seed shared across matched configurations.
            strict: Check base architecture and exact counts. Tiny tests disable
                these checks while retaining the projection shape checks.
        """
        super().__init__()
        self.encoder = encoder
        # Freeze first. Factors and head created afterwards remain trainable.
        encoder.requires_grad_(False)
        layers = encoder.layers
        hidden = encoder.config.hidden_size
        if strict:
            assert len(layers) == 22 and hidden == 768
        # fork_rng prevents construction from perturbing the training RNG stream.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            # The same seed gives each placement the same starting head.
            # Equation (1) counts four 768-entry rows and four biases.
            self.head = nn.Linear(hidden, 4, bias=True)
        early, late = CONFIGS[name]
        for i, layer in enumerate(layers):
            # In self-attention a query describes what this token seeks,
            # keys are compared with it, and values carry the information
            # to combine. Within each head, scaled query-key dot products
            # become weights via masked softmax. The output is a weighted
            # sum of values. For one head of width d over T tokens,
            # Q, K and V each have shape [T, d]. Q @ K.T / sqrt(d)
            # gives [T, T] scores. Masking excludes disallowed keys,
            # then row-wise softmax gives weights that sum to one.
            # Multiplication by V returns [T, d]. ModernBERT combines
            # local windows with global layers every third block from
            # index 0 (§6). The encoder handles these operations.
            base = layer.attn.Wqkv
            assert isinstance(base, nn.Linear)
            # One fused matrix stacks the three projections vertically.
            # For D = 768, each token produces 3D = 2,304 numbers. A
            # single adapter therefore updates Q, K and V jointly.
            assert (base.in_features, base.out_features) == (hidden, 3 * hidden)
            rank = early if i < len(layers)//2 else late
            if rank:
                with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                    # For training seed s and layer i, use 1000 * s + i.
                    # Skipping another layer cannot shift this layer's random
                    # draws. Identical shapes at the same seed and index match.
                    torch.manual_seed(seed * 1000 + i)
                    layer.attn.Wqkv = LoRALinear(base, rank)
        self.name = name
        # numel counts scalar entries. Only newly registered factors
        # inside the encoder require gradients. Check the actual totals
        # against the independent budget formula in common and the
        # one-million-parameter ceiling inherited from the mini-project.
        self.counts = {'adapter': sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and n.startswith('encoder.')),
                       'classifier': sum(p.numel() for p in self.head.parameters())}
        self.counts['total'] = sum(self.counts.values())
        assert self.counts['total'] < 1_000_000
        if strict:
            assert self.counts['adapter'] == adapter_count(name)
            assert self.counts['classifier'] == 3076

    def forward(self, input_ids, attention_mask):
        """Score the four classes for each article.

        Args:
            input_ids: Integer token IDs [N, T] for N padded sequences of length T.
            attention_mask: Binary tensor [N, T] marking usable positions.

        Returns:
            Raw logits [N, 4] in dataset label order. Cross-entropy accepts
            these unnormalized scores directly.
        """
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # [N, T, 768] -> [N, 768] -> [N, 4]. The linear head multiplies
        # each pooled row by its transposed weight and adds a shared bias.
        return self.head(mean_pool(hidden, attention_mask))

    def trainable_state(self):
        """Snapshot just the parameters that can change during training.

        Returns:
            Dict mapping parameter names to detached CPU tensors. Cloning
            prevents later updates from changing an in-memory snapshot.
        """
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        """Restore a compact snapshot into a matching classifier in place.

        Args:
            state: Name-to-tensor mapping from trainable_state. The caller
                must reconstruct the same frozen base revision and placement.
        """
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        assert set(state) == expected
        # The exact key check above protects all learned parameters.
        # Non-strict loading allows the omitted frozen weights and buffers.
        self.load_state_dict(state, strict=False)

def build(name, seed, revision):
    """Construct the research model using the base revision in the data manifest.

    Args:
        name: Configuration key in common.CONFIGS.
        seed: Integer for head and per-layer adapter initialization.
        revision: Hugging Face model commit to load from cache or the Hub.

    Returns:
        Classifier using PyTorch scaled dot-product attention (SDPA). The
        caller places it on the target device and sets training or eval mode.
    """
    encoder = AutoModel.from_pretrained(MODEL, revision=revision, attn_implementation='sdpa', reference_compile=False)
    # Activation checkpointing would recompute parts of the forward pass
    # during backward to save memory. Table 2 disables it. Saving weights
    # to disk for recovery is a separate operation in train.
    encoder.gradient_checkpointing_disable()
    return Classifier(encoder, name, seed)
