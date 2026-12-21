# Sourced by setup.sh, run.sh and Slurm; does not change your shell startup files.
PROJECT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_SCRATCH="${PROJECT_SCRATCH:-${SCRATCH:-$PROJECT_REPO/.work}/modernbert-lora}"
export HF_HOME="${HF_HOME:-$PROJECT_SCRATCH/huggingface}"
export PROJECT_DATA="${PROJECT_DATA:-$PROJECT_SCRATCH/data}"
export PROJECT_OUTPUT="${PROJECT_OUTPUT:-$PROJECT_SCRATCH/experiments-v1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_SCRATCH/matplotlib}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_SCRATCH/pip-cache}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p "$HF_HOME" "$PROJECT_DATA" "$PROJECT_OUTPUT" "$MPLCONFIGDIR" "$PIP_CACHE_DIR"
