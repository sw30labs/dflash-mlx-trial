#!/usr/bin/env bash
# One-time setup: create a project-local venv and install vendored dflash with
# the MLX backend, then sanity-check that the version-pinned mlx_lm internals
# DFlash relies on actually import. No model downloads happen here.
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$PROJ/.venv"

echo "==> Project:  $PROJ"
echo "==> Venv:     $VENV"

# Apple Silicon only — MLX has no x86 build.
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "!! MLX requires Apple Silicon (arm64). Detected: $ARCH" >&2
  echo "!! DFlash's MLX backend cannot run here. See README 'What's blocked'." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "!! 'uv' not found on PATH. Install it: https://docs.astral.sh/uv/" >&2
  exit 1
fi

# Python 3.10+ required by dflash; pin a known-good interpreter for the venv.
echo "==> Creating venv (python 3.12)"
# --clear so re-running setup (e.g. after `git -C vendor/dflash pull`) is idempotent.
uv venv --clear --python 3.12 "$VENV"

echo "==> Installing dflash[mlx] from vendored clone"
# mlx==0.31.2 / mlx-lm==0.31.3 are pinned by dflash's pyproject [mlx] extra.
# Non-editable on purpose: a uv editable-install .pth shim didn't get processed
# at interpreter startup in this environment, so `import dflash` silently failed.
# A normal install copies the package into site-packages — bulletproof. The
# vendored .git is kept, so to pick up upstream changes: `git -C vendor/dflash pull`
# then re-run this script.
VIRTUAL_ENV="$VENV" uv pip install "$PROJ/vendor/dflash[mlx]"

# Building from the local source drops build/ + *.egg-info/ into the vendored
# clone; remove them so `git -C vendor/dflash status` stays clean.
rm -rf "$PROJ/vendor/dflash/build" "$PROJ/vendor/dflash/dflash.egg-info"

echo "==> Import sanity check (no model download)"
# Use the venv interpreter directly — exactly how run.sh invokes everything.
"$VENV/bin/python" - <<'PY'
import mlx.core as mx
import mlx_lm
# These are the exact internal symbols DFlash's MLX model leans on; if a future
# mlx-lm reshuffles them, this is where it surfaces — not mid-benchmark.
from mlx_lm.models.qwen3 import MLP
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache
from dflash.model_mlx import load, load_draft, stream_generate, DFlashDraftModel

try:
    from mlx_lm.models.qwen3_5 import GatedDeltaNet  # noqa: F401
    gdn = "available (Qwen3.5 / gated-delta rollback supported)"
except Exception as e:  # pragma: no cover
    gdn = f"NOT available ({e}) — Qwen3.5-style drafts will be limited"

print(f"   mlx        : {mx.__version__}")
print(f"   mlx_lm     : {mlx_lm.__version__}")
print(f"   gated-delta: {gdn}")
print("   dflash.model_mlx imports OK")

# Tiny MLX op so we know the Metal backend really runs, not just imports.
a = mx.arange(1_000_000, dtype=mx.float32)
mx.eval(a @ a)
print(f"   metal smoke: matmul OK, peak mem {mx.get_peak_memory()/1e6:.1f} MB")
PY

echo ""
echo "==> Setup complete."
echo "    Next: ./scripts/run.sh            # runs the MLX smoke test (downloads models on first run)"
echo "          ./scripts/run.sh --help     # options (target/draft model, block size, etc.)"
