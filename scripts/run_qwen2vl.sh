#!/usr/bin/env bash
# Linux/macOS wrapper for the Qwen2-VL benchmark.
# Usage: scripts/run_qwen2vl.sh --limit 5 --fresh
#
# Override the interpreter if needed:
#   QWEN2VL_PYTHON=/path/to/venv/bin/python scripts/run_qwen2vl.sh ...
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src

if [ -n "${QWEN2VL_PYTHON:-}" ]; then
  PYTHON="$QWEN2VL_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python3"
fi

CONFIG="${QWEN2VL_CONFIG:-configs/qwen2vl.yaml}"
exec "$PYTHON" scripts/run_experiment.py --config "$CONFIG" "$@"
