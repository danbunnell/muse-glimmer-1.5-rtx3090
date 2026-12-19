# Muse Glimmer 1.5 (30B) on a Single RTX 3090 (512K & 1M Context)

Run **Muse Glimmer 1.5 30B** (text + vision + reasoning + tool calling) on a
**single 24 GB NVIDIA RTX 3090** with a full **512K or 1M context window**
completely inside VRAM — reaching **203–220 tok/s on code** and **72–101 tok/s
on prose** (up to **139–152 tok/s** sustained long-form) with **~3,000 tok/s
prefill** and zero CPU weight offloading.

> **Unofficial Personal Project Disclaimer:** This repository is an independent,
> personal community project. It is **not** an official release from Meta or Meta
> Superintelligence Labs, and is not affiliated with, endorsed by, or sponsored
> by Meta. All configs, scripts, patches, and benchmark results are personal
> experiments run on consumer hardware using publicly available weights and
> open-source inference engines. See [NOTICE.md](./NOTICE.md) for upstream
> licenses.

## Headline Results (Single RTX 3090 24 GB)

| Profile | Context | VRAM (Free) | Step Time | Decode (Prose) | Decode (Code) | Prefill (32K / 352K) | Vision | Quality vs BF16 |
|---|---|---|---|---|---|---|---|---|
| **512K + `sm_86` Patch (Fastest)** | 524,288 | **18.63 GiB** (5.0 free) | **`27.1–27.7 ms`** (+16.7%) | **72–101 tok/s** (139+ sustained) | **203–220 tok/s** (96–113 w/ reasoning) | **2,685** (@53K) / **1,193 tok/s** (+20%) | Yes (`1.55s`, 0 idle) | +0.97% PPL, 16/16 greedy match |
| **512K Stock Wheel (Easiest)** | 524,288 | **18.65 GiB** (5.0 free) | `30.8–32.4 ms` | **61–90 tok/s** (134–152 sustained) | **173–198 tok/s** (84–97 w/ reasoning) | **2,967** / **992 tok/s** | Yes (`1.53s`, 0 idle) | +0.97% PPL, chat/tools/reasoning pass |
| **1M (Max Context)** | 1,049,600 | **20.43 GiB** (3.1 free) | `27.7` / `32.4 ms` | **60–100 tok/s** (17.8 @ 908K) | **170–215 tok/s** (short ctx) | **2,953** / **970** (@500K) | Yes (0 idle) | +0.97% PPL, 3/3 needles @ 500K & 908K |

*Why two decode numbers?* Speculative decoding (DFlash-2) accepts **5.5–6.1
tokens/step** on structured code/YAML (`203–220 tok/s` direct) vs **2.0–3.1
tokens/step** on free-form prose and `<|thought|>` reasoning (`72–101 tok/s`
deterministic, `134–152 tok/s` sustained long-form). **Step Time** is the
hardware-invariant per-iteration latency across all prompts.

- **Default setup (upstream wheels):** `ExLlamaV3 v1.7.4` prebuilt wheel +
  `TabbyAPI` — zero compilation required.
- **Target weights:** 4.0 bpw EXL3 (`Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw`).
- **Draft model:** Calibrated 4.0 bpw mixed DFlash-2 (`aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`).
- **Included `sm_86` kernel patch (opt-in):** [`patches/exllamav3-sm86-reg-m16.patch`](./patches/exllamav3-sm86-reg-m16.patch) — pure user-space CUDA/C++ optimization for RTX 3090 (zero driver/kernel mods, runtime toggle `EXL3_REG_M16=0/1`). Cuts per-step decode time by **-4.35 to -4.62 ms/step (+16.0% to +16.7%)** on `4.0 bpw` and **-5.28 ms/step (+18.4%, up to 253.5 tok/s on code)** on `3.0 bpw`. See [docs/SETUP.md](./docs/SETUP.md) to build.
- **Runner-up option:** Need lowest short-context TTFT (`111 ms`) or a pure C++ binary without Python? See the custom [`llama.cpp` Ampere guide](./docs/LLAMA_CPP.md) (with [`patches/llama-cpp-sm86-opt.patch`](./patches/llama-cpp-sm86-opt.patch)).

## 512K vs 1M Tradeoffs

| Dimension | 512K Profile (`524,288`) | 1M Profile (`1,049,600`) |
|---|---|---|
| **Peak VRAM** | **18.63–18.65 GiB** (~5.0 GiB free) | **20.43 GiB** (~3.1 GiB free) |
| **Safe with Linux/Windows desktop GUI?** | **Yes** — plenty of headroom for compositors, browsers, and vision spikes | **Headless / light desktop recommended** — vision or heavy desktop apps can push close to 23–24 GiB |
| **Short-context decode speed** | `203–220 tok/s` code / `72–101 tok/s` prose (`sm_86` patch) or `173–198` / `61–90` (stock wheel) | Virtually identical (~1–2% variance) |
| **32K prefill speed** | `2,967 tok/s` (32K) / `2,685 tok/s` (53K) | `2,953 tok/s` (<0.5% difference) |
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

For full dependency pins, optional `sm_86` kernel build instructions, desktop
vs. headless notes, and client config, see [docs/SETUP.md](./docs/SETUP.md).

## Main Learnings

1. **Why 1M context fits in 20.4 GiB VRAM:** Muse Glimmer 1.5 uses a hybrid
   attention design: **39 of its 52 layers** use a fixed 2,048-token sliding
   window, and only **13 layers** keep full global history (with 2 key/value
   heads). With 4-bit KV cache (`Q4`), every extra 512K of context costs only
   **~1.8 GiB** of VRAM.
2. **ExLlamaV3 + calibrated DFlash-2 is the best overall stack on RTX 3090:**
   Compared to the reference `muse-inference` engine (which ran out of memory at
   262K because of double KV allocation and lacked vision on CUDA) and
   `llama.cpp` (faster short-prompt TTFT, but ~2x slower prefill), ExLlamaV3
   combines **~3,000 tok/s prefill**, **203–220 tok/s code decode**,
   **offloaded vision**, and **1M context** with `<1%` perplexity loss vs BF16.
3. **Calibrated draft quantization beats naive quantization:** Replacing a
   standard 5.0 bpw draft model with Aktor Lab's calibrated 4.0 bpw mixed
   DFlash-2 draft model (`1.71 GB`) both saved VRAM and increased accepted
   tokens per step, even slightly beating unquantized BF16 draft acceptance.
4. **Custom Ampere `sm_86` `M<=16` kernels push close to physical HBM limits:**
   Stock ExLlamaV3's batched `M=16` kernels stage quantized weights through
   shared memory and run separate unfused MLP / `lm_head` passes (~580 GB/s on
   4-bit, ~378 GB/s on 3-bit). Our opt-in patch
   ([`patches/exllamav3-sm86-reg-m16.patch`](./patches/exllamav3-sm86-reg-m16.patch))
   replaces shared-memory B staging with register warp-shuffle dequantization,
   fuses `gate+up+Hadamard+SiLU+down_had_in` into one pipeline, accelerates
   sliced `Q+K+V+G` attention projections, and adds direct-epilogue 6-bit
   `lm_head` + 3.5-bit draft kernels. Result: **~760–800 GB/s** aggregate weight
   throughput (**90–95% of RTX 3090 HBM peak**), cutting DFlash-2 step time from
   `31.6 → 27.2 ms` (**+16.0%**) on `4.0 bpw` and `34.0 → 28.8 ms` (**+18.4%**)
   on `3.0 bpw` — completely in user space with zero driver/kernel risk.
5. **Why 4.0 bpw still beats 3.0 bpw on RTX 3090:** Even after our +18.4%
   3-bit kernel speedup (closing the gap from 2.4 ms to 1.5 ms, hitting **253.5
   tok/s** on high-acceptance code), 3-bit still requires extra bit-unpacking
   shuffle instructions per tile, leaving `4.0 bpw` both **faster per step**
   (`27.2 ms` vs `28.8 ms`) and **higher quality** (+0.97% vs ~+3.2% PPL).
6. **Portability across RTX 3090 machines:** Because 100% of active weights and
   KV cache live on the GPU, performance is almost completely independent of CPU
   or system RAM. A standard 350W 3090 will perform within **~2–4%** on decode
   and **~5–10%** on long prefill compared to our 420W test card.
7. **Hardware ceiling check:** A dense 30B model at 4 bits (~14 GB text + 1.7 GB
   draft + 1.0 GB 6-bit head) must stream ~16.8 GB of weights every verification
   pass. At 844 GB/s measured HBM bandwidth, the raw weight-read floor is ~20 ms
   and our patched `27.1 ms/step` is already near the stock-clock silicon
   ceiling. Reaching 300+ tok/s on a single 3090 requires pushing DFlash-2
   acceptance from ~4–6 tokens/step toward ~9–10 tokens/step (or smaller
   2.5–3.0 bpw weights with next-gen drafters).

## Remaining Areas for More Performance (Estimated Gains)

After shipping the `sm_86` register-staged `M<=16` kernel patch above (+16–18%
per step), the remaining high-leverage paths for further speedups are:

| Opportunity | Target Area | Est. Impact | Tradeoff / Effort |
|---|---|---|---|
| **Multi-branch tree DFlash-2 verification** | Draft acceptance on prose/reasoning (`mean_len` ~2–3) | **+10% to +25%** decode on creative/reasoning prompts | Medium — verify compact 20–24 token tree instead of 15-token chain |
| **Next-gen / distilled DFlash-2 drafter** | Accepted tokens per step (`4–6 → 7–9` tok/step) | **+30% to +60%** decode across all prompts | Research/training — largest remaining lever since weights are already ~92% HBM-saturated |
| **Fused `llama.cpp` `gate+up+SiLU` + GPU top-K D2H** | `llama.cpp` runner-up (`32.4 → ~27–28 ms/round`) | **+12% to +16%** decode on `llama.cpp` | Medium — custom CUDA kernels in `ggml-cuda` (`nsys` confirmed `mul_mat_q_few` is 77% of GPU time while `dflash2_conv` is only 0.24 ms) |
| **RTX 3090 FP32-accum unlock (`gpu-unlock`)** | FlashAttention-2 at very long context | **+0–2%** decode, **+3–8%** @ 32K prefill, **+30–58%** @ 352K–908K prefill | Advanced — kernel-level driver override; only helps long-context prefill |
| **GDDR6X memory overclock (+800 to +1000 MHz)** | All weight-bandwidth-bound decode passes | **+6% to +9%** decode across the board | Hardware-dependent — requires tuning/stability testing per card |

## Detailed Documentation & Receipts

- **[docs/BENCHMARKS.md](./docs/BENCHMARKS.md)** — Full variant test matrix,
  RTX 3090 roofline measurements, `sm_86` kernel hill-climb log, 12-quant
  microbenchmarks, and 500K/908K needle recall receipts.
- **[docs/SETUP.md](./docs/SETUP.md)** — Exact pinned commits/wheels, opt-in
  `sm_86` patch build instructions, desktop vs headless VRAM notes, 350W vs 420W
  portability, and client setup.
- **[docs/LLAMA_CPP.md](./docs/LLAMA_CPP.md)** — Runner-up `llama.cpp` Ampere
  setup (`b13499 + PR #35154 + sm86-opt` patch) for lowest TTFT and pure C++
  deployment.
- **[receipts/](./receipts/)** — Raw JSON benchmark and verification outputs.
- **[NOTICE.md](./NOTICE.md)** — Independence disclaimer and upstream licenses.
