# Muse Glimmer 1.5 (30B) on a Single RTX 3090 (512K & 1M Context)

Run **Muse Glimmer 1.5 30B** (text, vision, reasoning, and tool calling) on a
**single 24 GB RTX 3090** with up to **1M context** fully inside VRAM —
hitting **307 tok/s on code** and **102–126 tok/s on prose** (**266 tok/s**
sustained) with **18.7 GiB peak VRAM** (~5 GiB free at 512K) and zero CPU
offloading.

> **Unofficial Personal Project Disclaimer:** This is an independent personal
> project. It is **not** an official release from Meta or Meta Superintelligence
> Labs, and is not affiliated with, endorsed by, or sponsored by Meta. All
> configs, patches, and results come from personal tests on consumer hardware
> using public weights and open-source engines. See [NOTICE.md](./NOTICE.md) for
> upstream licenses.

## Headline Results (Single RTX 3090 24 GB)

| Profile | Context | Peak VRAM (Free) | Step Time | Decode (Prose) | Decode (Code) | Prefill (Short / Deep) | Vision | Quality |
|---|---|---|---|---|---|---|---|---|
| **512K Full Patch (Fastest)** | 512K | **18.7–19.0 GiB** (~4.6–4.8 free) | **28.0 ms** | **102–175 tok/s** (234–266 sustained) | **305–307 tok/s** HumanEval (284–286 GSM8K) | 2,322 (@91K) / 1,082–1,148 (@352K) | Yes (0.96s) | HumanEval 40/40, GSM8K 39/40 ([Evals](./docs/EVALS.md)) |
| **512K Stock Wheel (`v1.7.5`, Easiest)** | 512K | **18.9 GiB** (~4.7 free) | 31–32 ms | **130.9 tok/s** (30s sustained) | **152–171 tok/s** (HTTP) | 2,967 (@32K) / 1,080 (@352K) | Yes (1.01s) | +0.06% PPL vs BF16, 6/6 gates PASS |
| **1M Max Context** | 1M | **20.4 GiB** (~3.1 free) | 28.0 / 32.4 ms | ~100–125 tok/s (17.8 @ 908K) | ~300 tok/s (short ctx) | 2,953 (@32K) / 970 (@500K) | Yes | 3/3 needles @ 500K & 908K |

*Structured code accepts more draft tokens per step than open prose; **Step Time**
is the fixed GPU latency per step across all prompts.*

- **Engine:** `ExLlamaV3 v1.7.5` + `TabbyAPI` (zero-compile wheel — includes our merged DFlash-2 draft fix from [`exllamav3#803`](https://github.com/turboderp-org/exllamav3/pull/803)).
- **Weights:** `aktor-lab` `4.0 bpw` EXL3 target (append-only history, `SHA256SUMS.txt`, image-calibrated 6-bit vision) + calibrated `4.0 bpw` DFlash-2 draft (`0 MiB` idle vision VRAM).
- **Opt-in CUDA patch:** [RTX 3090 + Tree-16 patch](./patches/exllamav3-sm86-reg-m16-tree16.patch) for the fastest `307 tok/s` numbers (user-space only).
- **Pure C++ alternative:** Need lowest short-prompt latency or no Python? See [docs/LLAMA_CPP.md](./docs/LLAMA_CPP.md).

## 512K vs 1M Tradeoffs

| Difference | 512K (`524,288`) | 1M (`1,049,600`) |
|---|---|---|
| **VRAM headroom** | ~4.8–5.0 GiB free | ~3.1 GiB free |
| **Desktop GUI safe?** | **Yes** — room for browsers, compositors, and vision spikes | **Headless or light desktop recommended** |
| **Deep recall tested** | 352K cold needle (`1,148 tok/s`) | 500K (`970 tok/s`) & 908K (`614 tok/s`), 3/3 needles |
| **Best for** | **Daily default** (coding, chat, agents) | Full codebases, long logs, or multi-book inputs |

## Quickstart

Requires Linux, an RTX 3090 (24 GB), CUDA 12.8+ driver (570+), `git`, Python
3.12, and `uv` (or `pip`).

```bash
git clone https://github.com/danbunnell/muse-glimmer-1.5-rtx3090.git
cd muse-glimmer-1.5-rtx3090

# Install pinned ExLlamaV3 + TabbyAPI and download weights (~19.5 GB total)
./scripts/setup.sh

# Start the OpenAI-compatible server on http://127.0.0.1:8000
./scripts/serve.sh 512k   # or: ./scripts/serve.sh 1m
```

Verify text and vision:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-EXL3-4.0bpw","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}' \
  | jq -r '.choices[0].message.content'

.venv/bin/python scripts/verify_vision.py
```

See [docs/SETUP.md](./docs/SETUP.md) for full version pins, optional CUDA
build steps, and client setup.

## Main Learnings

1. **1M context is cheap here:** Only 13 of 52 layers store full global history
   (39 use a fixed 2,048-token window). With 4-bit KV cache, doubling context
   from 512K to 1M adds only **~1.8 GiB** of VRAM.
2. **A 6-line draft bug cost +28% to +63% speed (now fixed upstream):**
   ExLlamaV3 `v1.7.4` shrank draft logits by 5x before the DFlash-2 selector
   ran. Our fix was merged upstream into **`ExLlamaV3 v1.7.5`**
   ([PR #803](https://github.com/turboderp-org/exllamav3/pull/803)), so the
   default wheel now includes it out of the box.
3. **16-node speculative trees beat chains (and 32-node trees):** Checking a
   16-node probability tree fits inside the same verification step (+0.3 ms) and
   rescues missed tokens on alternate branches. A 32-node tree slowed steps by
   +37% for too few extra tokens.
4. **Custom RTX 3090 kernels hit ~92% of HBM bandwidth:** Rewriting the small-batch
   (`M<=16`) kernels for Ampere cut step time from `31.6 → 27.2–28.0 ms` in pure
   user space.
5. **Calibrated `4.0 bpw` beats `3.0 bpw` and `5.0 bpw`:** Calibrated `4.0 bpw`
   draft weights beat uncalibrated `5.0 bpw` and BF16 in acceptance, while
   `4.0 bpw` target weights stay faster and higher quality than `3.0 bpw` on RTX
   3090.
6. **Portable across 3090 builds:** Everything fits on the GPU, so CPU and RAM
   barely matter. A stock 350W 3090 runs within ~2–4% on decode and ~5–10% on
   long prefill vs. our 420W card.

## Remaining Areas for More Performance

| Opportunity | Target | Est. Gain | Notes |
|---|---|---|---|
| **Distilled / next-gen drafter** | Accepted tokens on prose & reasoning | **+25–50%** decode | Biggest lever left; kernels are already ~92% HBM-saturated |
| **Fused `llama.cpp` MLP kernels** | `llama.cpp` runner-up | **+12–16%** decode | Custom `ggml-cuda` work |
| **3090 FP32-accum unlock** | Very long prefill (352K–908K) | **+30–58%** long prefill | Advanced driver override; ~0–2% on decode |
| **GDDR6X memory OC (+800–1000 MHz)** | All decode steps | **+6–9%** decode | Depends on silicon stability |

## Detailed Docs & Receipts

- **[docs/EVALS.md](./docs/EVALS.md)** — HumanEval-40, GSM8K-40, HTTP A/B tables, kernel parity, KV compaction, prefix-cache, concurrency, vision, and 352K needle checks.
- **[docs/BENCHMARKS.md](./docs/BENCHMARKS.md)** — Full engine/quant test matrix, RTX 3090 roofline, kernel hill-climb log, and rejected experiments.
- **[docs/SETUP.md](./docs/SETUP.md)** — Exact version pins, optional CUDA build instructions, and portability guide.
- **[docs/LLAMA_CPP.md](./docs/LLAMA_CPP.md)** — Pure C++ `llama.cpp` Ampere setup.
- **[receipts/](./receipts/)** — Raw JSON benchmark and eval outputs.
- **[NOTICE.md](./NOTICE.md)** — Disclaimer and upstream licenses.
