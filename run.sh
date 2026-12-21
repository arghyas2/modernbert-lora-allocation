#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/environment.sh
if [[ ! -x .venv/bin/python ]]; then
    echo 'Run bash setup.sh first.' >&2
    exit 1
fi
source .venv/bin/activate
command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command_name" in
  prepare) python -m project.prepare_data "$@" ;;
  check) python -m project.smoke --cpu-only "$@" ;;
  doctor) python -m project.doctor "$@" ;;
  smoke) python -m project.smoke "$@" ;;
  pilot) python -m project.pilot "$@" ;;
  train)
    python -m project.doctor
    python -m project.prepare_data
    if [[ ! -f "$PROJECT_OUTPUT/smoke_checks/passed.json" ]]; then
      python -m project.smoke
    fi
    pilot_args=()
    train_args=("$@")
    for ((i=0; i<${#train_args[@]}; i++)); do
      if [[ "${train_args[$i]}" == --settings ]]; then
        pilot_args=(--settings "${train_args[$((i+1))]}")
      fi
    done
    python -m project.pilot "${pilot_args[@]}"
    python -m project.run_suite "$@"
    ;;
  analyze) python -m project.analyze "$@" ;;
  test) python -m project.evaluate --finalize "$@" ;;
  *)
    echo 'Usage: bash run.sh {prepare|check|doctor|smoke|pilot|train|analyze|test} [options]'
    echo 'One seed: bash run.sh train --seeds 42'
    echo 'All three seeds: bash run.sh train'
    echo 'Final test analysis: bash run.sh analyze --split test --bootstrap 2000'
    ;;
esac
