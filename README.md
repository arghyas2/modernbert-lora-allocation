# Where Should We Adapt? Layer-Wise LoRA Allocation in ModernBERT

A controlled AG News study on **one NVIDIA A100 40 GB**, using `answerdotai/ModernBERT-base`. Research question: how do adapter placement and matched parameter budgets affect accuracy, training time, and memory? **Findings remain pending until experiments run.** CPU tests and GPU smoke outputs are never research results.

## Simplest workflow

Setup creates `.venv`, installs every pinned dependency, and installs a private Python 3.12 if one is not already available. No manual activation is needed with `run.sh`. Run setup where internet access is available, then use an allocated A100 40 GB session for training.

```bash
git clone <repository-url>
cd modernbert-lora-allocation
bash setup.sh
bash run.sh prepare
# Inside your allocated A100 session:
bash run.sh doctor
bash run.sh train --seeds 42
bash run.sh train                  # completes seeds 42, 43, 44; skips finished runs
bash run.sh analyze
# Only after the entire intended protocol is finalized:
bash run.sh test
bash run.sh analyze --split test --bootstrap 2000
```

`train` automatically runs data preparation, the GPU correctness checks (once), and the batch pilot before experiments. `bash run.sh check` runs CPU correctness checks. Every launcher command activates the environment and prints relevant progress. `doctor` prints the GPU, driver, Python/library versions and output paths.

The launcher uses `$SCRATCH/modernbert-lora` if NYU defines `SCRATCH`, otherwise `.work/modernbert-lora` inside this repository. To choose another persistent scratch location, set `export PROJECT_SCRATCH=/your/path` before **every session**; `PROJECT_DATA`, `PROJECT_OUTPUT`, and `HF_HOME` may also override individual paths. Keep the same paths when resuming. The automatic Python bootstrap uses [uv's versioned installer](https://docs.astral.sh/uv/getting-started/installation/), pinned to 0.6.17, and Python 3.12.9. Existing Python 3.12 installations are reused and their exact version is recorded. No administrator privileges or shell profile changes are required.

## Setup on NYU HPC

`setup.sh` supplies **Python 3.12** automatically if needed. You may optionally select an existing cluster Python with `PYTHON_BIN=/path/to/python3.12 bash setup.sh`. Account names, partitions, module names, and A100 resource syntax differ by NYU cluster; this repository does not assume them. Obtain an allocated session with one A100 40 GB before running GPU commands. Use `nvidia-smi` to verify the allocation. PyTorch uses its CUDA 12.4 wheel runtime; the host NVIDIA driver must support CUDA 12.4. No separately compiled FlashAttention is needed.

```bash
git clone <repository-url>
cd modernbert-lora-allocation
# Replace this with your actual persistent scratch directory.
export PROJECT_SCRATCH=/absolute/path/to/your/scratch/modernbert-lora
export HF_HOME="$PROJECT_SCRATCH/huggingface"
export PROJECT_DATA="$PROJECT_SCRATCH/data"
export PROJECT_OUTPUT="$PROJECT_SCRATCH/experiments-v1"
export MPLCONFIGDIR="$PROJECT_SCRATCH/matplotlib"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" "$PROJECT_DATA" "$PROJECT_OUTPUT" "$MPLCONFIGDIR"
bash setup.sh
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
python -m project.prepare_data
python -m project.smoke
python -m project.pilot
python -m project.run_suite --seeds 42
# Extends the same output directory; successful seed-42 runs are skipped.
python -m project.run_suite --seeds 42 43 44
python -m project.analyze
```

Internet access is required for setup and initial Hugging Face downloads. Run preparation where your cluster permits network access. `prepare_data` resolves and records immutable model/dataset commits, saves the tokenizer, caches data, and persists split indices. The GPU smoke step downloads the base weights if they are not cached. To prefetch on a network-enabled node after preparation:

```bash
python -c 'from project.common import DATA,read; from project.model import build; build("head_only",42,read(DATA/"manifest.json")["model_revision"])'
```

Then, if necessary, set `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` on compute nodes. Keep these variables unset until downloads have completed. Defaults without scratch variables are `./data` and `./outputs`.

The GPU smoke test performs CPU unit tests, full-weight BF16 gradient/freeze/reload checks, and interrupted-versus-continuous training in separate smoke directories. It takes longer than a single forward pass. Rerunning a partially completed GPU smoke requires moving/removing **only** `$PROJECT_OUTPUT/smoke_checks` (or choosing another output root); it refuses to reuse stale verification runs.

## Protocol

| Configuration | Early rank, layers 0–10 | Late rank, layers 11–21 | Adapter parameters |
|---|---:|---:|---:|
| head_only | 0 | 0 | 0 |
| uniform_low | 1 | 1 | 67,584 |
| early_only_low | 2 | 0 | 67,584 |
| late_only_low | 0 | 2 | 67,584 |
| uniform_medium | 2 | 2 | 135,168 |
| early_only_medium | 4 | 0 | 135,168 |
| late_only_medium | 0 | 4 | 135,168 |
| uniform_high | 4 | 4 | 270,336 |
| early_only_high | 8 | 0 | 270,336 |
| late_only_high | 0 | 8 | 270,336 |

The trainable classifier has **3,076** parameters in every run. Each fused QKV adapter adds `r × (768 + 2304)` parameters. Runtime assertions verify 22 layers, hidden size 768, every QKV shape, and counts below one million. Standard LoRA computes `W(x) + (alpha/r) B A x`, with `alpha=2r`, Kaiming-initialized A, zero B, and no dropout. No encoder biases are trained. Rank zero leaves the original projection untouched.

The frozen encoder feeds attention-mask-aware mean pooling and a biased 768→4 linear head. Frozen prefixes naturally run without an autograd graph because their inputs and parameters require no gradients; layers following an early adapter **retain** the graph. No `no_grad` block incorrectly cuts off early adapters. CPU tests explicitly check both behaviors.

The official 120,000 training items are stratified with split seed **1729** into 108,000 training and 12,000 validation items. The official 7,600 test items are reserved for the final command. Tokenization uses length 256 and dynamic padding to multiples of eight. Raw token lengths include special tokens and are stored before truncation; the manifest records truncation rates and the dataset's class mapping. Predictions retain original split-relative example IDs.

AdamW uses adapter LR 1e-4, head LR 1e-3, weight decay .01 on all trainable parameters, three epochs, effective batch 64, linear decay, ceil(6% of steps) warmup, clip norm 1.0, BF16 autocast with FP32 parameters/optimizer state, SDPA attention, and no gradient checkpointing or Torch compile. TF32 is disabled; training requests deterministic PyTorch algorithms with a fixed cuBLAS workspace configuration. Unsupported deterministic kernels fail during smoke checks rather than silently changing the protocol. The last effective batch contains 32 examples; its loss is normalized by its actual size. There are **1,688 optimizer steps per epoch, 5,064 total**, and **324,000 training examples processed**. Evaluation occurs after each epoch. Strict accuracy improvement selects the checkpoint, preserving the earliest epoch on ties.

The pilot tries batch sizes 64, 32, 16, 8, 4, 2, 1 on 256-token inputs for 12 steps across high-budget placements and the baseline, each in a fresh process. It requires 15% memory headroom. The resulting physical batch size and accumulation factor are shared across the matrix; it is never tuned per configuration. Seeds 42, 43, 44 use isolated per-layer adapter RNG, identical per-seed head initialization, and explicit identical per-epoch permutations. Floating-point results across different GPU/software environments need not be bitwise identical.

`configs/defaults.json` exposes training settings. To use changes, select a **new output directory**, then supply `--settings configs/custom.json` to both `project.pilot` and `project.run_suite`/`project.train`. Maximum length, effective batch, precision, backend, and disabled checkpointing are fixed protocol constraints. Never mix protocols in one comparison.

## Individual runs and resume

```bash
python -m project.train --config early_only_medium --seed 42
python -m project.run_suite --seeds 42 --configs head_only uniform_low early_only_low late_only_low
```

Rerun the same command to resume an incomplete run or skip a completed run. Each configuration/seed has its own directory and OS lock. Atomic `last.pt` files include trainable weights, optimizer, scheduler, Python/NumPy/PyTorch/CUDA RNG states, epoch/batch cursor, logs, timing counters, and full identity. Checkpoints are written every 200 optimizer steps and each epoch. A crash replays work since the last committed checkpoint; no partial gradient accumulation is restored. `--stop-after 1` deliberately exits after committing step one for resume testing.

Source code, settings, data manifest, batch size, software and GPU hardware are compared before reuse; conflicts fail instead of overwriting results. Keep the source and environment fixed during the study. Portable checkpoints omit frozen base weights and reference the immutable model commit; move checkpoints together with the prepared data/tokenizer and make that base revision accessible through the cache/network. Only load trusted project checkpoints: the RNG/optimizer payload uses Python pickle.

## Final test evaluation

After the complete intended matrix and all protocol choices are fixed, lock the run inventory and evaluate:

```bash
python -m project.evaluate --finalize
python -m project.evaluate  # safely skips existing test results
python -m project.analyze --split test --bootstrap 2000
```

`--finalize` is your explicit declaration that model/protocol selection is over. A one-seed finalized inventory cannot later be expanded to three seeds in place: complete the intended matrix first. Evaluation runs in a separate process per checkpoint and never selects models using test scores. Do not revise the study based on test results.

## Outputs and interpretation

`$PROJECT_OUTPUT/research/<configuration>/seed_<seed>/` contains `config.json`, `last.pt`, `best.pt`, `logs.json` (step losses/LRs/times and epoch validation metrics), `complete.json` (counts, runtime, memory, steps/examples), validation metrics and predictions, and final test metrics/predictions when requested. Metrics include accuracy, macro-F1, and per-class precision/recall/F1/support. Prediction records include ID, label, prediction, all class probabilities, and pre-truncation token length.

`$PROJECT_OUTPUT/analysis/{validation,test}/` contains per-run and aggregate CSV/Markdown tables, accuracy versus budget, time versus accuracy, memory versus accuracy, learning curves, per-run confusion matrices, paired placement gaps, disagreement records, and ten high-confidence mistakes per run (with text when raw cached data is accessible). Length bins are `(0,64]`, `(64,128]`, `(128,192]`, `(192,256]`, and `>256`, with counts. Empty bins have missing accuracy. Group means and **sample** SD show completed-seed counts; one-seed SD is undefined, not evidence of zero variation. Plot error bars show zero extent when SD is undefined; consult the tables' counts.

Placement comparisons use only overlapping seeds at each budget. Optional final-test paired bootstrap resamples aligned example IDs jointly across the completed seed pairs and reports percentile 95% intervals for the mean accuracy difference. These intervals are conditional on the observed seeds, do not represent population-level seed uncertainty, and are not multiplicity-corrected. Report the seed counts, paired seed SD, intervals, and this limitation. The head-only model is the quantitative baseline; the rank-by-placement matrix is the independent extension, not a claimed implementation of AdaLoRA.

Timing synchronizes CUDA. Training wall time starts after model/data/optimizer initialization and includes validation and checkpoint saving; final best-checkpoint prediction export is outside this interval. Active training time excludes validation/checkpoint saving. Steady-state throughput excludes the first ten optimizer steps. Peak allocated and reserved bytes are reset before each training epoch and sampled at training step boundaries; the maximum across epochs is reported, excluding validation peaks. Reserved memory may retain allocator caches from preceding validation. Each experiment starts in a fresh process on the same GPU. Resumed totals count committed work and exclude downtime and work lost after the last checkpoint. Avoid comparing interrupted runs' timing against uninterrupted runs without disclosing the interruption. Batch setup, timing conventions, driver, device, library versions and precision are saved. Actual resource requirements and results remain pending the A100 pilot.

## Slurm

Prepare the virtual environment first. Export the scratch variables above and submit from the repository root. Obtain actual account, partition, and A100 GRES values from your NYU cluster documentation/admin; placeholders below are intentionally not invented:

```bash
export NYU_ACCOUNT='<your-account>'
export NYU_PARTITION='<your-partition>'
export NYU_A100_GRES='<your-cluster-A100-gres>'
sbatch --account="$NYU_ACCOUNT" --partition="$NYU_PARTITION" \
  --gres="$NYU_A100_GRES" --export=ALL scripts/slurm.sh
```

The script requests one task, eight CPUs, 48 GB host RAM, and 24 hours; adjust wall time to your allocation and measured pilot/runtime. Your GRES value must request **one A100 40 GB**. The script uses the same launcher/environment defaults, prepares data, verifies smoke checks, runs the pilot, trains all seeds, and analyzes validation. A wall-time interruption can be resumed by resubmitting with the same environment. Test finalization remains a separate command.

## Verification and report

```bash
python -m project.smoke --cpu-only
```

CPU tests use small randomly initialized ModernBERTs for gradients and full-size meta-device models for all exact parameter counts. They require no downloaded model or data. See [verification status](docs/VERIFICATION.md), [eight-page report outline](docs/REPORT_OUTLINE.md), and [references](docs/REFERENCES.md).

Coding-LLM acknowledgment: OpenAI Codex assisted with repository implementation, tests, and documentation. The project author is responsible for reviewing the implementation, running experiments, interpreting results, and following course disclosure requirements. No empirical findings are supplied by the coding assistant.
