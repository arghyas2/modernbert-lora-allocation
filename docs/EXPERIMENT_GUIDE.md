# Detailed experiment guide

Run the setup and environment commands in the [README](../README.md) before using the Python commands below.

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
python -m project.analyze --split test --bootstrap 10000
```

`--finalize` is your explicit declaration that model/protocol selection is over. A one-seed finalized inventory cannot later be expanded to three seeds in place: complete the intended matrix first. Evaluation runs in a separate process per checkpoint and never selects models using test scores. Do not revise the study based on test results.

## Outputs and interpretation

`$PROJECT_OUTPUT/research/<configuration>/seed_<seed>/` contains `config.json`, `last.pt`, `best.pt`, `logs.json` (step losses/LRs/times and epoch validation metrics), `complete.json` (counts, runtime, memory, steps/examples), validation metrics and predictions, and final test metrics/predictions when requested. Metrics include accuracy, macro-F1, and per-class precision/recall/F1/support. Prediction records include ID, label, prediction, all class probabilities, and pre-truncation token length.

`$PROJECT_OUTPUT/analysis/{validation,test}/` contains per-run and aggregate CSV/Markdown tables, accuracy versus budget, time versus accuracy, memory versus accuracy, learning curves, per-run confusion matrices, paired placement gaps, disagreement records, and ten high-confidence mistakes per run (with text when raw cached data is accessible). Length bins are `(0,64]`, `(64,128]`, `(128,192]`, `(192,256]`, and `>256`, with counts. Empty bins have missing accuracy. Group means and **sample** SD show completed-seed counts; one-seed SD is undefined, not evidence of zero variation. Plot error bars show zero extent when SD is undefined; consult the tables' counts.

Placement comparisons use only overlapping seeds at each budget. Optional final-test paired bootstrap resamples aligned example IDs jointly across the completed seed pairs and reports percentile 95% intervals for the mean accuracy difference. These intervals are conditional on the observed seeds, do not represent population-level seed uncertainty, and are not multiplicity-corrected. Report the seed counts, paired seed SD, intervals, and this limitation. The head-only model is the quantitative baseline; the rank-by-placement matrix is the independent extension, not a claimed implementation of AdaLoRA.

Timing synchronizes CUDA. Training wall time starts after model/data/optimizer initialization and includes validation and checkpoint saving; final best-checkpoint prediction export is outside this interval. Active training time excludes validation/checkpoint saving. Steady-state throughput excludes the first ten optimizer steps. Peak allocated and reserved bytes are reset before each training epoch and sampled at training step boundaries; the maximum across epochs is reported, excluding validation peaks. Reserved memory may retain allocator caches from preceding validation. Each experiment starts in a fresh process on the same GPU. Resumed totals count committed work and exclude downtime and work lost after the last checkpoint. Avoid comparing interrupted runs' timing against uninterrupted runs without disclosing the interruption. Batch setup, timing conventions, driver, device, library versions and precision are saved. The recorded pilot and resources are available in `results/provenance/`.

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

CPU tests use small randomly initialized ModernBERTs for gradients and full-size meta-device models for all exact parameter counts. They require no downloaded model or data. See [verification status](VERIFICATION.md), [eight-page report outline](REPORT_OUTLINE.md), and [references](REFERENCES.md).

Coding-LLM acknowledgment: OpenAI Codex assisted with repository implementation, tests, and documentation. The project author is responsible for reviewing the implementation, running experiments, interpreting results, and following course disclosure requirements. No empirical findings are supplied by the coding assistant.
