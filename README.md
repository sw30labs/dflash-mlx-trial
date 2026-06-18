<div align="center">

# ⚡ DFlash × MLX

**Block-diffusion speculative decoding for Qwen3.6-27B — running natively on Apple Silicon.**

[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple)](https://www.apple.com/mac/)
[![MLX](https://img.shields.io/badge/backend-MLX-orange)](https://github.com/ml-explore/mlx)
[![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Speedup](https://img.shields.io/badge/speedup-~3.4×-brightgreen)](#-verified-results)

*Same output as plain decoding. ~3.4× faster. Zero CUDA.*

</div>

---

## TL;DR

[**DFlash**](https://github.com/z-lab/dflash) is a lightweight **block-diffusion draft model for speculative decoding**: it drafts a whole block of tokens *in parallel*, the full model verifies them in **one** forward pass, and you keep the matching prefix. The result is **byte-for-byte identical** to normal decoding — just faster, because more tokens land per verify step.

This repo points DFlash's first-class **MLX backend** at **Qwen3.6-27B** and measures the speedup on a Mac. It also documents serving the same pair through **[oMLX](#-bonus-serve-it-through-omlx-openai-api)** behind an OpenAI-compatible API.

```bash
git clone https://github.com/sw30labs/dflash-mlx-trial.git
cd dflash-mlx-trial
./scripts/setup.sh    # venv + deps (no downloads)
./scripts/run.sh --target mlx-community/Qwen3.6-27B-bf16 --draft z-lab/Qwen3.6-27B-DFlash
```

---

## 🏎️ Verified results

Smoke test on an **Apple M3 Ultra (512 GB)** — full-precision **`mlx-community/Qwen3.6-27B-bf16`** target + **`z-lab/Qwen3.6-27B-DFlash`** drafter, 512 tokens, greedy:

| Metric | Baseline (mlx_lm) | **DFlash (MLX)** |
|---|---:|---:|
| Throughput | 12.6 tok/s | **42.3 tok/s** |
| Mean tokens accepted / step | 1.0 | **7.33** |
| Peak memory | — | 57.7 GB |
| **Speedup** | 1.0× | **≈ 3.37×** |

> A previous run on the smaller `Qwen3.5-4B` pair hit ~2.0×. The bigger and slower the target, the **more** the parallel drafting pays off — here the drafter lands **7.33 tokens per verify step**.

---

## 🧠 How it works

```mermaid
flowchart TD
    A["prompt"] --> B["DFlash draft model<br/>(block diffusion)"]
    B -->|"drafts a block of ~16 tokens<br/>in parallel"| C["target model<br/>verifies the whole block<br/>in ONE forward pass"]
    C -->|"accept matching prefix<br/>(mean 7.3 / step here)"| D["accepted tokens"]
    C -->|"reject + correct first mismatch"| D
    D --> E{"more to generate?"}
    E -->|yes| B
    E -->|no| F["output<br/>(identical to plain decoding,<br/>~3.4× faster)"]

    classDef draft fill:#1f6feb,stroke:#0b3a8c,color:#fff;
    classDef target fill:#9e6a03,stroke:#5a3d02,color:#fff;
    classDef out fill:#238636,stroke:#10401d,color:#fff;
    class B draft;
    class C target;
    class F out;
```

Speculative decoding is **lossless**: the target model verifies every drafted token, so the final text matches what plain autoregressive decoding would produce. DFlash just makes the *drafting* fast and parallel, so more tokens get accepted per verify step.

---

## 🚀 Quick start

```bash
./scripts/setup.sh          # one-time: venv + deps + import sanity check (no downloads)
./scripts/run.sh            # default Qwen3.5-4B pair; downloads on first run, then benchmarks
```

`run.sh` flags pass straight through to [`examples/mlx_smoke_test.py`](examples/mlx_smoke_test.py):

```bash
./scripts/run.sh --prompt "Write a haiku about Metal."      # your own prompt
./scripts/run.sh --max-tokens 1024                          # generate more (cap; model max = 262K ctx)
./scripts/run.sh --enable-thinking                          # turn on the model's thinking mode
./scripts/run.sh --no-baseline                              # DFlash only, skip the slow baseline
./scripts/run.sh --help                                     # full option list

# the headline pair — full-fidelity 27B target:
./scripts/run.sh --target mlx-community/Qwen3.6-27B-bf16 --draft z-lab/Qwen3.6-27B-DFlash
```

You can also run DFlash's own multi-dataset benchmark (gsm8k / math500 / humaneval / …):

```bash
./scripts/run.sh benchmark --model Qwen/Qwen3.6-27B --draft-model z-lab/Qwen3.6-27B-DFlash \
    --dataset gsm8k --max-samples 32 --enable-thinking
```

### Target precision — pick your fidelity/size

DFlash is **lossless relative to the target**, so quantizing the target only shifts *its* baseline quality. 4-bit is **not** required — with enough RAM, go full bf16:

| Repo | Precision | Size | Notes |
|---|---|---:|---|
| `mlx-community/Qwen3.6-27B-bf16` | bf16 (full) | ~54 GB | ⭐ best fidelity |
| `mlx-community/Qwen3.6-27B-8bit` | 8-bit | ~27 GB | ~lossless |
| `mlx-community/Qwen3.6-27B-6bit` / `-5bit` / `-4bit` | 6/5/4-bit | ↓ | smaller, faster load |

> ⚠️ Use the **base** `mlx-community/Qwen3.6-27B-*` repos. Skip the `*-AEON / Heretic / abliterated / Claude-distilled / MTP` variants — those are finetunes, not the base model the drafter was trained against.

---

## 🌐 Bonus: serve it through oMLX (OpenAI API)

[oMLX](https://omlx.com) is a local, production-style OpenAI-compatible MLX server — and it has **first-class DFlash support**. The mental model: **you don't serve the drafter**; you enable DFlash *on the target model* and point it at the drafter.

1. **Add both models** (oMLX dashboard → *Download from Hugging Face*):
   - target: `mlx-community/Qwen3.6-27B-bf16`
   - draft: `z-lab/Qwen3.6-27B-DFlash`
2. **Enable DFlash on the target** (its *Settings → DFlash*):
   - `dflash_enabled = true`
   - `dflash_draft_model = z-lab/Qwen3.6-27B-DFlash`

   then **Load** the model. _(API equivalent — needs admin auth: `PUT /admin/api/models/<id>/settings`.)_
3. **Call it** — speculation is transparent:

   ```bash
   curl -s http://127.0.0.1:8000/v1/chat/completions \
     -H "Authorization: Bearer $OMLX_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{
       "model": "Qwen3.6-27B-bf16",
       "messages": [{"role": "user", "content": "How many divisors does 196 have?"}],
       "max_tokens": 512
     }'
   ```

> The drafter pairs only with the **dense Qwen3.6-27B** target — don't pair it with a different model (e.g. a `35B-A3B` MoE); the geometry won't match.

---

## ✅ What works · 🚫 caveats

- **Loads despite the "3.6" name.** The config's `model_type` is `qwen3_5`, so the version-pinned `mlx_lm 0.31.3` internals (`qwen3` MLP, `gated_delta` rollback) resolve and the model runs out of the box. `setup.sh` verifies these imports before you ever touch a model.
- **Apple Silicon only.** MLX has no x86 build; `setup.sh` hard-stops on non-arm64. DFlash's CUDA backends (vLLM / SGLang / Transformers) are out of scope here — this is the MLX path only. Note the upstream model card documents *only* CUDA; MLX/oMLX is this project's contribution.
- **Models cache** under `~/.cache/huggingface` and are shared between the CLI trial and oMLX, so re-runs start in seconds.
- **`uv` required** for the venv and installs.

---

## 📁 Layout

```
dflash-mlx-trial/
├── vendor/dflash/         # vendored z-lab/dflash (MIT) — installed by setup.sh
├── scripts/
│   ├── setup.sh           # venv + install dflash[mlx] + import check
│   └── run.sh             # MLX smoke test (or the full dflash benchmark)
├── examples/
│   └── mlx_smoke_test.py  # single-prompt baseline-vs-DFlash comparison
└── README.md
```

---

## 🙏 Credits & links

- **DFlash** by [z-lab](https://z-lab.ai) — vendored under `vendor/dflash/` (MIT). · [repo](https://github.com/z-lab/dflash) · [paper](https://arxiv.org/abs/2602.06036) · [blog](https://z-lab.ai/projects/dflash/)
- **MLX** / **MLX-LM** by Apple — <https://github.com/ml-explore/mlx> · <https://github.com/ml-explore/mlx-lm>
- This wrapper is MIT-licensed — see [`LICENSE`](LICENSE).
