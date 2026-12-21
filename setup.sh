#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/environment.sh
# Reuse a valid Python 3.12, or install a private interpreter automatically.
if [[ -n "${PYTHON_BIN:-}" ]]; then
    "$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "PYTHON_BIN must be Python 3.12"'
elif command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
    PYTHON_BIN="$(command -v python3)"
else
    mkdir -p .tools
    export UV_INSTALL_DIR="$PWD/.tools"
    export UV_NO_MODIFY_PATH=1
    export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
    export UV_CACHE_DIR="$PROJECT_SCRATCH/uv-cache"
    if [[ ! -x .tools/uv ]]; then
        curl --proto '=https' --tlsv1.2 -LsSf https://github.com/astral-sh/uv/releases/download/0.6.17/uv-installer.sh -o .tools/uv-installer.sh
        sh .tools/uv-installer.sh
    fi
    .tools/uv python install 3.12.9
    PYTHON_BIN="$(.tools/uv python find 3.12.9)"
fi
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip==25.0.1
if [[ "$(uname -s)" == Linux ]]; then
    .venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
else
    # Allows offline-model CPU checks on a developer Mac.
    .venv/bin/pip install torch==2.6.0
fi
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/pip check
.venv/bin/pip freeze > environment-resolved.txt
printf '\nSetup complete. Python environment: %s/.venv\n' "$PWD"
printf 'Data: %s\nOutputs: %s\nNext: bash run.sh prepare\n' "$PROJECT_DATA" "$PROJECT_OUTPUT"
