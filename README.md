# Muse Glimmer 1.5 (30B) on a Single RTX 3090 (512K & 1M Context)

Run **Muse Glimmer 1.5 30B** (text + vision + reasoning + tool calling) on a
**single 24 GB NVIDIA RTX 3090** with a full **512K or 1M context window**
completely inside VRAM — reaching **307 tok/s on HumanEval code** (**286 tok/s**
on GSM8K reasoning, **146–290 tok/s** on full-file/API code) and **102–126 tok/s
on prose** (**266 tok/s** sustained long-form) with **~2,600–3,000 tok/s
prefill**, **18.7 GiB peak VRAM (~5 GiB free @ 512K)**, and zero CPU weight
offloading.

> **Unofficial Personal Project Disclaimer:** This repository is an independent,
> personal community project. It is **not** an official release from Meta or Meta
> Superintelligence Labs, and is not affiliated with, endorsed by, or sponsored
> by Meta. All configs, scripts, patches, and benchmark results are personal
> experiments run on consumer hardware using publicly available weights and
> open-source inference engines. See [NOTICE.md](./NOTICE.md) for upstream
> licenses.

## Headline Results (Single RTX 3090 24 GB)

| Profile | Context | VRAM (Free) | Step Time | Decode (Prose) | Decode (Code) | Prefill (32K–56K / 352K) | Vision | Quality & Evals |
|---|---|---|---|---|---|---|---|---|
| **512K Full Patch (`sm_86` + Raw Head + Tree-16, Fastest)** | 524,288 | **18.74 GiB** (~4.8 free) | **`28.0 ms`** | **102–126 tok/s** (**266 tok/s** sustained) | **307 tok/s** HumanEval (**286** GSM8K, **146–290** code/YAML) | **2,626** (@56K) / **1,148 tok/s** | Yes (`1.09s`, 0 idle) | **HumanEval-40: 39/40 (97.5%)**, **GSM8K-40: 40/40 (100%)** ([docs/EVALS.md](./docs/EVALS.md)) |
| **512K Stock Wheel (Zero-Compile + Optional 6-Line Fix)** | 524,288 | **18.65 GiB** (~5.0 free) | `30.8–32.4 ms` | **61–90 tok/s** (+28–63% w/ 6-line fix) | **173–198 tok/s** (+28–63% w/ 6-line fix) | **2,967** (@32K) / **992 tok/s** | Yes (`1.53s`, 0 idle) | +0.97% PPL vs BF16, chat/tools/reasoning pass |
| **1M (Max Context)** | 1,049,600 | **20.43 GiB** (~3.1 free) | `28.0` / `32.4 ms` | **100–125 tok/s** (`17.8` @ 908K) | **~300 tok/s** HumanEval (short ctx) | **2,953** (@32K) / **970** (@500K) | Yes (0 idle) | +0.97% PPL, 3/3 needles @ 500K & 908K |

*Why two decode numbers?* Speculative decoding (DFlash-2 with lossless 16-node
tree verification) accepts **5.1–8.6 tokens/step** on structured code and math
(`146–307 tok/s`) vs **2.8–3.5 tokens/step** on open-ended prose and heavy
reasoning (`102–126 tok/s` deterministic, `266 tok/s` sustained long-form).
**Step Time** is the hardware-invariant per-iteration latency across all
prompts.

- **Default setup (upstream wheels):** `ExLlamaV3 v1.7.4` prebuilt wheel +
  `TabbyAPI` — zero compilation required.
- **Target weights:** 4.0 bpw EXL3 (`Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw`).
- **Draft model:** Calibrated 4.0 bpw mixed DFlash-2 (`aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`).
- **Zero-compile 6-line Python fix (works on stock wheels):** [`patches/exllamav3-dflash2-raw-head.patch`](./patches/exllamav3-dflash2-raw-head.patch) — fixes an upstream DFlash-2 logit-scaling bug on Muse Glimmer 1.5 (`lm_head` `pre_scale=0.196` + `softcap=20.0` compressed draft logits 5.1x relative to the selector's pairwise term), giving **+28% to +63% free decode speed** with zero target logit impact.
- **Full `sm_86` + Raw Head + Tree-16 patch (fastest):** [`patches/exllamav3-sm86-reg-m16-tree16.patch`](./patches/exllamav3-sm86-reg-m16-tree16.patch) — combines our RTX 3090 register-staged `M<=16` kernels (+16% step speed), the raw-head fix, and lossless 16-node multi-branch DFlash-2 tree verification (+71–72% on HumanEval-40 and GSM8K-40 at identical pass rates). Pure user-space CUDA/Python with runtime toggles (`EXL3_REG_M16`, `EXL3_DFLASH2_RAW_HEAD`, `EXL3_DFLASH2_TREE`). See [docs/SETUP.md](./docs/SETUP.md) and [docs/EVALS.md](./docs/EVALS.md).
- **Runner-up option:** Need lowest short-context TTFT (`111 ms`) or a pure C++ binary without Python? See the custom [`llama.cpp` Ampere guide](./docs/LLAMA_CPP.md) (with [`patches/llama-cpp-sm86-opt.patch`](./patches/llama-cpp-sm86-opt.patch)).

## 512K vs 1M Tradeoffs

| Dimension | 512K Profile (`524,288`) | 1M Profile (`1,049,600`) |
|---|---|---|
| **Peak VRAM** | **18.65–18.74 GiB** (~4.8–5.0 GiB free) | **20.43 GiB** (~3.1 GiB free) |
| **Safe with Linux/Windows desktop GUI?** | **Yes** — plenty of headroom for compositors, browsers, and vision spikes | **Headless / light desktop recommended** — vision or heavy desktop apps can push close to 23–24 GiB |
| **Short-context decode speed** | `307 tok/s` HumanEval / `102–126` prose (`266` sustained) w/ full patch; `173–198` / `61–90` stock | Virtually identical (~1–2% variance) |
| **32K–56K prefill speed** | `2,967 tok/s` (32K) / `2,626–2,685 tok/s` (53K–56K) | `2,953 tok/s` (<0.5% difference) |
| **Deep-context prefill & recall** | Verified 352K cold needle (`992–1,193 tok/s`, exact recall) | Verified 500K (`970 tok/s`, `26.4 tok/s` decode, 3/3 needles) & 908K (`614 tok/s`, `17.8 tok/s` decode, 3/3 needles) |
| **When to choose** | **Default for daily coding, chat, agents, and desktop use** | When feeding entire codebases, log dumps, or multi-book documents (>512K tokens) |

## Quickstart

Requires Linux with an NVIDIA RTX 3090 (24 GB VRAM), CUDA 12.8+ driver (570+),
`git`, Python 3.12, and `uv` (or standard `pip`).

```bash
git clone https://github.com/danbunnell/muse-glimmer-1.5-rtx3090.git
cd muse-glimmer-1.5-rtx3090

# 1. Install pinned ExLlamaV3 + TabbyAPI and download pinned 4.0 bpw weights (~19.5 GB total)
./scripts/setup.sh

# 2. Start the OpenAI-compatible server (default: 512K on http://127.0.0.1:8000)
./scripts/serve.sh 512k
# Or for full 1M context:
# ./scripts/serve.sh 1m
```

Verify with a quick test request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-exl3-4.0bpw",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64
  }' | jq -r '.choices[0].message.content'
```

To verify multimodal image input (vision runs on demand with zero idle VRAM):

```bash
.venv/bin/python scripts/verify_vision.py
```

For full dependency pins, the zero-compile 6-line raw-head fix, optional full
`sm_86` + Tree-16 build instructions, desktop vs. headless notes, and client
config, see [docs/SETUP.md](./docs/SETUP.md).

## Main Learnings

1. **Why 1M context fits in 20.4 GiB VRAM:** Muse Glimmer 1.5 uses a hybrid
   attention design: **39 of its 52 layers** use a fixed 2,048-token sliding
   window, and only **13 layers** keep full global history (with 2 key/value
   heads). With 4-bit KV cache (`Q4`), every extra 512K of context costs only
   **~1.8 GiB** of VRAM.
2. **A 6-line logit-scale bug was leaving +28% to +63% draft speed on the table:**
   Muse Glimmer 1.5's target `lm_head` applies `pre_scale = 0.196116`
   (`1/sqrt(26)`) and `softcap = 20.0`. Stock ExLlamaV3 passed those shrunk
   logits into DFlash-2's candidate selector, making its unscaled pairwise term
   5.1x too strong and causing the drafter to pick worse tokens. Bypassing
   `pre_scale` and `softcap` on draft-only head calls (`EXL3_DFLASH2_RAW_HEAD=1`)
   recovers **+28% to +63%** decode throughput immediately with zero change to
   target outputs.
3. **Lossless 16-node speculative trees add another +15% to +22% at ~0.3 ms cost:**
   Because DFlash-2 already scores top-`k` candidates per position in one draft
   pass, building a 16-node probability tree on GPU (`~153 us`) and verifying it
   inside the same `M=16` target pass (`28.0 ms/step`) adds almost no latency
   while rescuing misses on alternative branches. Verified with bit-exact Layer 0
   parity (`0.000000` diff), forced SWA-ring/page-boundary KV compaction, 100%
   prefix-cache reuse, and identical **39/40 HumanEval-40** & **40/40 GSM8K-40**
   scores ([docs/EVALS.md](./docs/EVALS.md)).
4. **Custom Ampere `sm_86` `M<=16` kernels saturate ~92% of RTX 3090 HBM:**
   Stock ExLlamaV3's batched `M=16` kernels stage quantized weights through
   shared memory and run separate unfused MLP / `lm_head` passes (~580 GB/s on
   4-bit). Our register-staged warp-shuffle GEMM + fused `gate+up+Hadamard+SiLU`
   + sliced `Q+K+V+G` + direct-epilogue 6-bit `lm_head` pushes effective weight
   bandwidth to **~760–800 GB/s** (**90–95% of RTX 3090 peak**), cutting step
   time from `31.6 → 27.2–28.0 ms` in pure user-space CUDA.
5. **Calibrated 4.0 bpw beats 3.0 bpw and uncalibrated 5.0 bpw:** Aktor Lab's
   calibrated 4.0 bpw mixed DFlash-2 draft model (`1.71 GB`) beats both naive
   5.0 bpw drafts and unquantized BF16 in acceptance, while `4.0 bpw` target
   weights remain both **faster per step** (`27.2 ms` vs `28.8 ms`) and **higher
   quality** than `3.0 bpw` on RTX 3090.
6. **Why 32-node trees did not beat 16-node trees on RTX 3090:** We built and
   tested a full `M=32` kernel + `tree-32` pipeline; stepping from `M=16 → M=32`
   increased step time by `+37%` (`28.0 → 38–40 ms/step`) while only adding
   `+0–17%` accepted tokens, making `tree-16` the clear Pareto winner across
   every workload.
7. **Portability across RTX 3090 machines:** Because 100% of active weights and
   KV cache live on the GPU, performance is almost completely independent of CPU
   or system RAM. A standard 350W 3090 will perform within **~2–4%** on decode
   and **~5–10%** on long prefill compared to our 420W test card.

## Remaining Areas for More Performance (Estimated Gains)

With the RTX 3090 running at **~92% HBM saturation (`28.0 ms/step`)** and
lossless `tree-16` + raw-head draft selection shipped, the remaining levers are:

| Opportunity | Target Area | Est. Impact | Tradeoff / Effort |
|---|---|---|---|
| **Next-gen / distilled DFlash-2 drafter** | Accepted tokens per step on prose & reasoning (`3–5 → 6–9` tok/step) | **+25% to +50%** decode across open-ended prompts | Research/training — largest remaining lever now that kernels & tree verification are saturated |
| **Fused `llama.cpp` `gate+up+SiLU` + GPU top-K D2H** | `llama.cpp` runner-up (`32.4 → ~27–28 ms/round`) | **+12% to +16%** decode on `llama.cpp` | Medium — custom CUDA kernels in `ggml-cuda` |
| **RTX 3090 FP32-accum unlock (`gpu-unlock`)** | FlashAttention-2 at very long context | **+0–2%** decode, **+3–8%** @ 32K prefill, **+30–58%** @ 352K–908K prefill | Advanced — kernel-level driver override; only helps long-context prefill |
| **GDDR6X memory overclock (+800 to +1000 MHz)** | All weight-bandwidth-bound decode passes | **+6% to +9%** decode across the board | Hardware-dependent — requires tuning/stability testing per card |

## Detailed Documentation & Receipts

- **[docs/EVALS.md](./docs/EVALS.md)** — Full correctness, quality, and
  stability verification suite (HumanEval-40, GSM8K-40, live HTTP A/B, Layer 0
  bit-exact parity, SWA-ring/page-boundary compaction, prefix-cache reuse,
  352K cold needle, concurrency, vision, and tools).
- **[docs/BENCHMARKS.md](./docs/BENCHMARKS.md)** — Full variant test matrix,
  RTX 3090 roofline measurements, `sm_86` kernel & DFlash-2 tree hill-climb log,
  12-quant microbenchmarks, and 500K/908K needle recall receipts.
- **[docs/SETUP.md](./docs/SETUP.md)** — Exact pinned commits/wheels, 6-line
  zero-compile raw-head patch, full `sm_86` + Tree-16 build instructions,
  desktop vs headless VRAM notes, 350W vs 420W portability, and client setup.
- **[docs/LLAMA_CPP.md](./docs/LLAMA_CPP.md)** — Runner-up `llama.cpp` Ampere
  setup (`b13499 + PR #35154 + sm86-opt` patch) for lowest TTFT and pure C++
  deployment.
- **[receipts/](./receipts/)** — Raw JSON benchmark and verification outputs.
- **[NOTICE.md](./NOTICE.md)** — Independence disclaimer and upstream licenses.
