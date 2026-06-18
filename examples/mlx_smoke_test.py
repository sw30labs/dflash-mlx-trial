#!/usr/bin/env python3
"""End-to-end MLX smoke test for DFlash speculative decoding.

Runs the *same prompt* twice on Apple Silicon:

  1. baseline  — plain autoregressive decoding via mlx_lm.stream_generate
  2. dflash    — block-diffusion speculative decoding via dflash.model_mlx

and reports tok/s for each, the speedup, and the mean accepted block length
(how many draft tokens the target accepted per step — the whole point of DFlash).

This mirrors dflash/benchmark.py's `_run_mlx`, trimmed to a single prompt with
no dataset download, so it's a fast first-run check that the pipeline works on
this machine.

Models are pulled from Hugging Face on first run and cached under
~/.cache/huggingface. Override with --target / --draft or the TARGET_MODEL /
DRAFT_MODEL env vars.
"""
from __future__ import annotations

import argparse
import os
import sys
import time


# Defaults straight from DFlash's MLX quick-start (README). Smallest supported
# pair, so the fastest thing to download for a first run.
DEFAULT_TARGET = os.environ.get("TARGET_MODEL", "Qwen/Qwen3.5-4B")
DEFAULT_DRAFT = os.environ.get("DRAFT_MODEL", "z-lab/Qwen3.5-4B-DFlash")
DEFAULT_PROMPT = "How many positive whole-number divisors does 196 have?"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DFlash MLX smoke test: baseline vs speculative decoding.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--target", default=DEFAULT_TARGET, help="target / verifier model (HF id)")
    p.add_argument("--draft", default=DEFAULT_DRAFT, help="DFlash draft model (HF id)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="user prompt")
    p.add_argument("--block-size", type=int, default=None, help="draft block size (default: draft config)")
    p.add_argument("--max-tokens", type=int, default=512, help="max new tokens to generate")
    p.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = greedy)")
    p.add_argument("--enable-thinking", action="store_true", help="enable model 'thinking' in chat template")
    p.add_argument("--no-baseline", action="store_true", help="skip the baseline run (dflash only)")
    p.add_argument("--no-stream", action="store_true", help="don't print tokens as they generate")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # Imported here so --help works without a heavy import / before deps exist.
    import mlx.core as mx
    from mlx_lm import stream_generate as baseline_stream_generate
    from mlx_lm.sample_utils import make_sampler

    from dflash.model_mlx import load, load_draft, stream_generate

    sampler = make_sampler(temp=args.temperature)

    print(f"==> target : {args.target}")
    print(f"==> draft  : {args.draft}")
    t0 = time.perf_counter()
    model, tokenizer = load(args.target)
    draft = load_draft(args.draft)
    block_size = args.block_size if args.block_size is not None else int(draft.config.block_size)
    print(f"==> loaded in {time.perf_counter() - t0:.1f}s | block_size={block_size}")

    messages = [{"role": "user", "content": args.prompt}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
    except TypeError:
        # Some templates don't take enable_thinking.
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    # Warmup — first call compiles Metal kernels; don't let that pollute timing.
    print("==> warmup")
    warm = tokenizer.encode("Hi")
    list(baseline_stream_generate(model, tokenizer, warm, 3, sampler=sampler))
    list(stream_generate(model, draft, tokenizer, warm, block_size, 3, sampler=sampler))

    baseline_tps = None
    if not args.no_baseline:
        print("\n===== baseline (mlx_lm autoregressive) =====")
        n_bl, baseline_tps = 0, 0.0
        for r in baseline_stream_generate(model, tokenizer, prompt, args.max_tokens, sampler=sampler):
            if not args.no_stream:
                print(r.text, end="", flush=True)
            n_bl += 1
            baseline_tps = r.generation_tps
        print(f"\n-- baseline: {n_bl} tok @ {baseline_tps:.1f} tok/s")

    print("\n===== dflash (block-diffusion speculative) =====")
    n_df, dflash_tps, accepts = 0, 0.0, []
    for r in stream_generate(model, draft, tokenizer, prompt, block_size, args.max_tokens, sampler=sampler):
        if not args.no_stream:
            print(r.text, end="", flush=True)
        n_df += len(r.tokens)
        dflash_tps = r.generation_tps
        accepts.append(r.accepted)
    mean_accept = sum(accepts) / len(accepts) if accepts else 0.0

    print(f"\n-- dflash: {n_df} tok @ {dflash_tps:.1f} tok/s")
    print("\n===== summary =====")
    print(f"   draft block size       : {block_size}")
    print(f"   mean accepted / step   : {mean_accept:.2f}  (1.0 = no speculative gain)")
    print(f"   dflash throughput      : {dflash_tps:.1f} tok/s")
    if baseline_tps:
        print(f"   baseline throughput    : {baseline_tps:.1f} tok/s")
        print(f"   speedup                : {dflash_tps / baseline_tps:.2f}x")
    print(f"   peak memory            : {mx.get_peak_memory() / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n(interrupted)", file=sys.stderr)
        sys.exit(130)
