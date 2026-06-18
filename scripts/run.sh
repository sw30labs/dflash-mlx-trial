#!/usr/bin/env bash
# Run the MLX smoke test (default) or the built-in dflash benchmark.
#
#   ./scripts/run.sh                         # smoke test, default Qwen3.5-4B pair
#   ./scripts/run.sh --max-tokens 1024       # pass-through flags to the smoke test
#   ./scripts/run.sh --target mlx-community/gemma-4-31b-it-4bit --draft z-lab/gemma-4-31B-it-DFlash
#   ./scripts/run.sh benchmark --dataset gsm8k --max-samples 32 ...   # full dflash benchmark
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$PROJ/.venv"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "!! venv not found at $VENV — run ./scripts/setup.sh first." >&2
  exit 1
fi

# `run.sh benchmark ...` -> dflash's own multi-dataset benchmark (mlx backend).
if [[ "${1:-}" == "benchmark" ]]; then
  shift
  exec "$VENV/bin/python" -m dflash.benchmark --backend mlx "$@"
fi

exec "$VENV/bin/python" "$PROJ/examples/mlx_smoke_test.py" "$@"
