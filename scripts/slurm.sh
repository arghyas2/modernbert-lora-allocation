#!/usr/bin/env bash
#SBATCH --job-name=modernbert-lora
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
# Pass NYU account, partition and A100 GPU resource syntax to sbatch (see README).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
source scripts/environment.sh
bash run.sh train
bash run.sh analyze
# Final test evaluation is a separate explicit post-protocol command.
