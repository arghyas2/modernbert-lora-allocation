# Verification status

Verified locally on 2026-12-20, macOS ARM64, Python 3.12, PyTorch 2.6.0, Transformers 4.51.3. No CUDA GPU was available. This is implementation verification, not experimental evidence.

Passed:

- `bash setup.sh`: environment creation/reuse, pinned dependencies, editable installation, and `pip check`.
- `bash run.sh check`: 21 CPU tests, including all ten full-architecture parameter counts on the meta device; placement/ranks; padding-aware pooling; unchanged frozen weights; classifier and adapter gradients/updates; no graph in frozen prefixes; gradient propagation through frozen suffixes; identical head initialization and data order; checkpoint prediction equality; optimizer/scheduler/RNG restoration; end-to-end interrupted-versus-continuous production-loop equivalence; completed-run skipping and conflict rejection; aligned paired bootstrap; and analysis artifact generation from isolated test fixtures.
- Real `fancyzhx/ag_news` download, tokenization and saved split reuse: 108,000 train, 12,000 validation, 7,600 test, balanced class counts, disjoint train/validation IDs, matching saved split digest, and all tokenized inputs at most 256 tokens.
- Real pretrained ModernBERT CPU forward/backward pass with `early_only_low`: 67,584 adapter + 3,076 classifier = 70,660 trainable parameters; all intended trainable parameters had gradients and all frozen parameters had none. Input batch shape was 2 × 88. This was not training/evaluation of a research run.
- Python compilation and shell syntax checks.

Resolved revisions used for local data/model compatibility verification:

- Model: `8949b909ec900327062f0ebf497f51aef5e6f0c8`.
- Dataset: `eb185aade064a813bc0b7f42de02595523103ca4`.
- Split digest: `5e1916bf03200f1c1679475dc192ba499949696f426c60934c1e09185f5e318f`.

HPC preparation resolves and records revisions in its own persistent manifest. To reproduce these exact revisions, invoke `project.prepare_data --model-revision <model-commit> --dataset-revision <dataset-commit>` consistently in a fresh data directory.

Still requires the allocated A100 40 GB:

- Linux CUDA 12.4 wheel/driver compatibility and BF16 deterministic SDPA execution.
- Full-weight GPU gradient/freeze/reload checks and actual CUDA interrupted-run equivalence (`bash run.sh smoke`, automatically included by `train`).
- Batch-size pilot, memory headroom, and actual runtime/throughput (`bash run.sh pilot`, automatically included by `train`).
- All research training, validation/test metrics, and scientific findings.
- NYU Slurm submission with the user's actual account, partition and A100 resource settings.

The optional private-Python bootstrap branch is documented from uv's installer interface but was not exercised locally because Python 3.12 was already installed. Matplotlib emitted non-fatal deprecation warnings from its transitive pyparsing dependency during local tests.

Downloaded data, model weights, the virtual environment, local caches and test artifacts are ignored by Git. No research metrics or generated findings are committed.
