# Where Should We Adapt? Layer-Wise LoRA Allocation in ModernBERT

**Arghya Srivastav · Myron Weng — Deep Learning Final Project, December 2026**

We ask how LoRA placement and parameter budget affect news-classification accuracy, training time, and GPU memory. We compare early-only, uniform, and late-only adaptation at three matched budgets, plus a classifier-only baseline: **10 configurations × 3 seeds = 30 completed runs**.

## Start here

| What you want to do | Where to go |
|---|---|
| Read the paper | [Eight-page report](report/report.pdf) |
| Inspect the findings immediately | [Executed notebook](notebooks/reproduce_results.ipynb) — outputs are already included |
| Recompute results on your laptop | [CPU reproduction below](#1-reproduce-the-main-results-on-cpu) |
| Train all models again | [A100 reproduction below](#2-repeat-the-full-experiments-on-an-a100) |
| Inspect raw evidence | [Saved predictions and logs](results/research/), [provenance](results/provenance/) |
| Read implementation and timing details | [Detailed experiment guide](docs/EXPERIMENT_GUIDE.md) |

## Main findings

Test accuracy below is **mean ± sample standard deviation across seeds 42, 43, 44**, expressed in percent.

| Adapter budget | Early-only | Late-only | Uniform |
|---|---:|---:|---:|
| 67,584 | 92.03 ± 0.01 | 91.99 ± 0.04 | **92.57 ± 0.11** |
| 135,168 | 92.37 ± 0.21 | 92.23 ± 0.03 | **92.99 ± 0.10** |
| 270,336 | 92.67 ± 0.08 | 92.51 ± 0.04 | **93.35 ± 0.09** |

The head-only baseline reaches **90.23 ± 0.07%**. Uniform placement has the highest test accuracy at every budget in every seed. At the high budget, late-only uses **30.8% less training-loop time** and **45.9% less peak allocated memory** than uniform, at a cost of **0.84 percentage points** in accuracy.

See the [complete test table](results/analysis/test/summary.md) for macro-F1 and efficiency measurements. The notebook recomputes the paper's paired bootstrap intervals and changes in placement gaps across budgets.

## 1. Reproduce the main results on CPU

Use this workflow to verify the submitted results without a GPU, pretrained model weights, dataset downloads, or retraining. Internet access is required to clone the repository and install the necessary Python dependencies. Once setup is complete, the notebook can run offline using the experimental results included in the repository.

### Step 1 — Get the repository

```bash
git clone https://github.com/arghyas2/modernbert-lora-allocation.git
cd modernbert-lora-allocation
```

### Step 2 — Create the environment

With Python 3.12 installed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
```

If Python 3.12 is unavailable, `bash setup.sh` installs a private interpreter and the project environment automatically. Then run `source .venv/bin/activate` and `python -m pip install -r requirements-notebook.txt`.

### Step 3 — Execute the notebook

```bash
python scripts/execute_notebook.py
```

Wait for `Executed notebook saved: ...`. Open [notebooks/reproduce_results.ipynb](notebooks/reproduce_results.ipynb) in VS Code with the Jupyter extension, or view the committed executed version on GitHub. This command updates the notebook's displayed outputs locally.

The notebook:

1. Checks all 30 runs and recomputes validation/test accuracy and macro-F1 from all 60 prediction files.
2. Rebuilds the main numerical table, displaying means, standard deviations and seed counts.
3. Displays saved budget, efficiency and validation-learning plots.
4. Recomputes paired placement comparisons and budget interactions with **10,000 bootstrap samples**.
5. Recomputes class F1, pooled confusion counts and prediction disagreements, and displays saved length-bin statistics and representative mistakes.
6. Displays the recorded model/data revisions, settings, GPU and software environment.

**Expected checks:** `Verified 30 completed runs...`, `All runs have identical recorded protocols.`, and `Uniform leads at every matched budget...`.

The original committed analysis files used 2,000 bootstrap samples. The notebook uses 10,000, matching the paper, and its intervals agree with the paper's rounded values. Bootstrap intervals condition on the three observed seeds and are not corrected for multiple comparisons.

## 2. Repeat the full experiments on an A100

**Use this path only to retrain the models.** It requires an allocated **NVIDIA A100 40 GB**, a driver compatible with the PyTorch CUDA 12.4 runtime, internet for initial downloads, and writable storage. The original study recorded about **5.07 aggregate training-loop hours** across all 30 runs; allow additional time for setup, checks, downloads and evaluation. Runtime varies with the environment.

Clone and enter the repository as in Step 1 above. Choose a fresh output location so the rerun has its own artifacts. Replace the example scratch path below with your assigned directory, and use the same exports whenever resuming.

### Step 1 — Set up the environment and storage

```bash
export PROJECT_SCRATCH=/your/assigned/scratch/modernbert-reproduction
export PROJECT_DATA="$PROJECT_SCRATCH/data"
export PROJECT_OUTPUT="$PROJECT_SCRATCH/experiments-v1"
export HF_HOME="$PROJECT_SCRATCH/huggingface"
bash setup.sh
source scripts/environment.sh
source .venv/bin/activate
bash run.sh doctor
```

`doctor` must report that the A100 40 GB checks passed. All following commands run from the repository root in this environment.

### Step 2 — Reuse the original split and exact model/data revisions

```bash
mkdir -p "$PROJECT_DATA"
cp results/provenance/split_indices.npz "$PROJECT_DATA/split_indices.npz"
python - <<'PY'
import json, subprocess, sys
from pathlib import Path
m = json.loads(Path('results/provenance/manifest.json').read_text())
subprocess.run([
    sys.executable, '-m', 'project.prepare_data',
    '--model-revision', m['model_revision'],
    '--dataset-revision', m['dataset_revision'],
], check=True)
PY
```

This downloads the recorded versions, reuses the exact saved indices, and caches tokenization. The commands below call the Python modules directly so preparation does not switch back to the launcher's default `main` revision arguments.

### Step 3 — Check correctness and run the batch pilot

```bash
python -m project.smoke
python -m project.pilot
```

The original pilot selected **physical batch 64**, with no gradient accumulation. Confirm the same selection for a matching rerun. Smoke artifacts are separate from research results.

### Step 4 — Train all three seeds and inspect validation

```bash
python -m project.run_suite --seeds 42 43 44
python -m project.analyze
```

Each configuration runs in a separate process, sequentially. For a smaller initial run, use `--seeds 42`; rerunning the full command skips completed runs and resumes incomplete ones. The completed validation summary should contain **10 rows with `accuracy_count = 3`**.

**Resume interrupted training.** Restore the same environment/path exports and rerun `python -m project.run_suite --seeds 42 43 44`, followed by `python -m project.analyze`. Checkpoints are saved every 200 optimizer steps and each epoch. Keep the code, settings and recorded software and hardware consistent. The training script reports configuration conflicts before reusing results.

### Step 4 alternative — Train all three seeds with Slurm

After Step 3, use this option **instead of running Step 4 interactively**. One batch job trains all 30 runs in sequence and generates the validation summary. You can log out after submission. Test evaluation remains a separate step.

From the repository root, keep the environment variables from Step 1 exported. Replace both placeholders with your Slurm account and a partition that provides **A100 40 GB** GPUs. In an active NYU Open OnDemand GPU session, run `echo "$SLURM_JOB_ACCOUNT $SLURM_JOB_PARTITION"` to see the account and partition for that session.

```bash
account="<your-slurm-account>"
partition="<your-a100-partition>"

sbatch \
    --job-name=modernbert-reproduction \
    --account="$account" \
    --partition="$partition" \
    --gres=gpu:1 \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=8 \
    --mem=48G \
    --time=12:00:00 \
    --export=ALL \
    --chdir="$PWD" \
    --output="$PROJECT_OUTPUT/slurm-%j.out" \
    --error="$PROJECT_OUTPUT/slurm-%j.err" \
    --wrap='
        export PYTHONUNBUFFERED=1
        .venv/bin/python -m project.run_suite --seeds 42 43 44 &&
        .venv/bin/python -m project.analyze
    '
```

The example requests one GPU on a dedicated A100 partition. If your partition offers multiple GPU types, use your cluster’s resource syntax to request one A100 40 GB explicitly.

**Check the job status.** Save the ID printed by `sbatch`. For example, if you see `Submitted batch job 123456`, run the following commands with `123456` replaced by your job ID.

```bash
job_id=123456
squeue -j "$job_id"
```

In the `ST` column, `PD` means pending, `CF` means Slurm is preparing the allocated resources, and `R` means running.

**Should you reconnect from a new terminal,** restore the output path you used in Step 1 and the job ID printed by `sbatch`. This example assumes you used your NYU scratch directory and the default output folder. Replace `123456` with your actual job ID.

```bash
export PROJECT_OUTPUT="$SCRATCH/modernbert-reproduction/experiments-v1"
job_id=123456
```

If you used a custom output directory, set `PROJECT_OUTPUT` to its full path instead. If you forgot the ID, run `squeue -u "$USER"` to find active jobs or `ls "$PROJECT_OUTPUT"/slurm-*.out | grep -oP '(?<=slurm-)\d+(?=\.out$)'` to see the IDs in the log filenames. You can monitor a submitted job from a login terminal without activating `.venv` or requesting another GPU.

**Check the logs.** Once the job starts, use the command below to see the last 30 lines of each log. The `.out` file shows training progress, and the `.err` file shows warnings and errors.

```bash
tail -n 30 "$PROJECT_OUTPUT/slurm-$job_id.out" "$PROJECT_OUTPUT/slurm-$job_id.err"
```

The command returns to the prompt immediately. Run it again for an update.

Once the job leaves the queue, check its final state.

```bash
sacct -X -j "$job_id" --format=JobID,State,Elapsed,ExitCode
```

Before Step 5, confirm that the job shows `COMPLETED` with exit code `0:0` and that `$PROJECT_OUTPUT/analysis/validation/summary.csv` lists 10 configurations with `accuracy_count = 3` each. If the job stopped early, check the error log, resolve the cause and resubmit with the same paths to resume.

### Step 5 — Evaluate the held-out test set

Use this step after either version of Step 4. If you are still in the same A100 session with the repository's virtual environment activated and all environment variables from Step 1 intact, skip to Verify the completed runs. Otherwise, follow the instructions below to restore the training environment.

**Restore the training environment in a new session.** Open a Bash terminal on an allocated A100 40 GB node. Return to the original repository and restore the four paths from Step 1. The example assumes you cloned the repository under `$SCRATCH`. Adjust the paths if you used different locations during training.

```bash
cd "$SCRATCH/modernbert-lora-allocation"

export PROJECT_SCRATCH="$SCRATCH/modernbert-reproduction"
export PROJECT_DATA="$PROJECT_SCRATCH/data"
export PROJECT_OUTPUT="$PROJECT_SCRATCH/experiments-v1"
export HF_HOME="$PROJECT_SCRATCH/huggingface"

source scripts/environment.sh
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
bash run.sh doctor
```

Check that Python points to the repository’s `.venv/bin/python`, that `doctor` prints the original data and output directories, and that the A100 40 GB checks pass. You can reuse the existing environment, prepared data and checkpoints without rerunning setup or training. You do not need the Slurm job ID for evaluation.

**Verify the completed runs.** From the repository root, count the completed runs and inspect the validation summary.

```bash
find "$PROJECT_OUTPUT/research" -name complete.json | wc -l
cut -d, -f1,6 "$PROJECT_OUTPUT/analysis/validation/summary.csv"
```

Expect **30 completed runs** and **10 configurations**, each with `accuracy_count = 3`. If either check fails, verify your paths and resolve any missing runs before continuing. The first invocation of `--finalize` locks the list of completed runs in `$PROJECT_OUTPUT/final_protocol.json`.

**Run test evaluation and analysis.** Once all 30 runs are complete and the protocol is fixed, run both commands in the same GPU session.

```bash
python -m project.evaluate --finalize &&
python -m project.analyze --split test --bootstrap 10000
```

Evaluation is quiet while working. It saves a `test_metrics.json` for each completed evaluation. After all 30 finish, analysis prints the test summary and writes plots and tables to `$PROJECT_OUTPUT/analysis/test/`.

**Resume interrupted evaluation.** Restore the same environment/path exports and rerun the two commands above. Evaluation skips checkpoints with completed test results.

## Dataset, model and training settings

| Item | Setting |
|---|---|
| Dataset | `fancyzhx/ag_news`; World, Sports, Business, Sci/Tech |
| Split | 108,000 train / 12,000 validation / 7,600 official test; stratified split seed 1729 |
| Encoder | `answerdotai/ModernBERT-base`; 22 layers, hidden size 768 |
| Adapted modules | Fused attention `Wqkv`, 768 → 2304; original encoder weights frozen |
| Layer groups | Early 0–10; late 11–21 |
| Uniform ranks | 1, 2, 4; concentrated placements use 2, 4, 8 in their selected half |
| LoRA | Alpha = 2 × rank; dropout 0; zero-initialized B |
| Classification | Mask-aware mean pooling; biased linear head, 3,076 trainable parameters |
| Tokenization | Maximum length 256; dynamic padding to multiples of 8 |
| Optimizer | AdamW; adapter LR 1e-4; head LR 1e-3; weight decay 0.01 |
| Training | 3 epochs; batch 64; 5,064 optimizer steps; 324,000 examples processed per run |
| Schedule | Linear decay; 6% warmup; gradient norm clipping at 1.0 |
| Precision / backend | BF16 autocast / SDPA; gradient checkpointing disabled |
| Model selection | Best epoch validation accuracy; earliest epoch wins ties |
| Repetition | Seeds 42, 43, 44; matched classifier initialization and example order within seed |
| Recorded hardware | NVIDIA A100-SXM4-40GB on NYU HPC |

Exact revisions and settings are in [the manifest](results/provenance/manifest.json), [pilot](results/provenance/pilot.json), and each run's `config.json`. Timing measures committed work and excludes downtime/replayed work from interruptions. Recorded metadata establishes matching GPU model/software, not physical GPU identity or exclusive use; see [report consistency notes](docs/REPORT_CONSISTENCY.md).

## Where files are saved

| Location | Contents |
|---|---|
| `report/report.pdf` | Provided final paper |
| `notebooks/reproduce_results.ipynb` | Executed CPU verification and analysis |
| `results/research/<config>/seed_<seed>/` | Committed configs, logs, completion records, validation/test metrics and predictions |
| `results/analysis/{validation,test}/` | Committed tables, figures, comparisons and failure analysis |
| `results/provenance/` | Exact split, revisions, pilot and locked final protocol |
| `$PROJECT_DATA` | Prepared dataset and tokenizer for a new training run |
| `$PROJECT_OUTPUT/research/` | New training outputs, including `best.pt` and resumable `last.pt` |
| `$PROJECT_OUTPUT/analysis/` | New analysis tables and plots |

`results/analysis/test/learning_curves.csv` contains **validation learning curves**; the directory name identifies the analysis invocation. Test performance was not used to select epochs.

Model weights, training checkpoints, environments and caches are excluded from Git. Checkpoints from the original study are stored in the separate HPC backup; a fresh clone can reproduce them by training. The committed predictions are sufficient for the CPU notebook.

## Additional documentation and access

- [Detailed experiment guide](docs/EXPERIMENT_GUIDE.md): parameter counts, timing definitions, individual runs, resume, advanced settings and Slurm.
- [Correctness checks](docs/VERIFICATION.md) and [tests](tests/test_correctness.py).
- [References](docs/REFERENCES.md): ModernBERT, LoRA, AdaLoRA and AG News.

Repository for course staff: **https://github.com/arghyas2/modernbert-lora-allocation**. Before submission, confirm that the repository opens while signed out, or grant the course staff access if the repository is private.

**Acknowledgment:** OpenAI Codex assisted with code, documentation and the verification notebook. ChatGPT assisted with result verification, analysis and report drafting. The authors are responsible for the experiments, interpretation and submission.
