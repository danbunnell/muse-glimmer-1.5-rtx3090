# Muse Glimmer 1.5 (30B) on a Single RTX 3090 (512K & 1M Context)

> **Unofficial Personal Project Disclaimer:** This repository is an independent,
> personal community project. It is **not** an official release from Meta or Meta
> Superintelligence Labs, and is not affiliated with, endorsed by, or sponsored
> by Meta. All configs, scripts, and benchmark results are personal experiments
> run on consumer hardware using publicly available weights and open-source
> inference engines. See [NOTICE.md](./NOTICE.md) for upstream licenses.

A reproducible, single-GPU setup for running **Muse Glimmer 1.5 30B** (text +
vision + reasoning + tool calling) on a **single 24 GB NVIDIA RTX 3090** with a
full **512K** or **1M** token context window — completely inside VRAM, with zero
CPU weight offloading.

## Headline Results (Single RTX 3090 24 GB)

| Profile | Context Window | Peak VRAM | Free VRAM | Decode Speed (Sustained) | Prefill (32K) | Cold Prefill (352K) | Vision | Quality vs BF16 |
|---|---|---|---|---|---|---|---|---|
| **512K (Recommended)** | 524,288 | **18.65 GiB** | 5.0 GiB | **134.4 tok/s** (30s) / **151.5 tok/s** (full avg) | **2,967 tok/s** | **992 tok/s** | Yes (0 idle VRAM) | +0.97% PPL, 6/6 Sybil pass |
| **1M (Max Context)** | 1,049,600 | **20.43 GiB** | 3.1 GiB | **130–150 tok/s** (short) / **17.8 tok/s** (@ 908K) | **2,953 tok/s** | **970 tok/s** (@ 500K) | Yes (0 idle VRAM) | +0.97% PPL, 3/3 needles @ 500K & 908K |

- **Engine:** `ExLlamaV3 v1.7.4` + `TabbyAPI` (OpenAI-compatible API).
- **Target weights:** 4.0 bpw EXL3 (`Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw`).
- **Draft model:** Calibrated 4.0 bpw mixed DFlash-2 (`aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`).
- **Runner-up option:** Need faster short-context burst decode (`169.6 tok/s` avg, `111 ms` TTFT) and can trade away half the prefill speed? See the custom [`llama.cpp` Ampere guide](./docs/LLAMA_CPP.md).

## 512K vs 1M Tradeoffs

| Dimension | 512K Profile (`524,288`) | 1M Profile (`1,049,600`) |
|---|---|---|
| **Peak VRAM** | **18.65 GiB** (~5.0 GiB free) | **20.43 GiB** (~3.1 GiB free) |
| **Safe with Linux/Windows desktop GUI?** | **Yes** — plenty of headroom for compositors, browsers, and vision spikes | **Headless / light desktop recommended** — vision or heavy desktop apps can push close to 23–24 GiB |
| **Short-context decode speed** | `134.4` tok/s (30s) / `151.5` tok/s (full) / `70.4` tok/s (`bench.py` mixed median) | Virtually identical (~1–2% variance) |
| **32K prefill speed** | `2,967 tok/s` | `2,953 tok/s` (<0.5% difference) |
| **Deep-context prefill & recall** | Verified 352K cold needle (`992 tok/s`, exact recall) | Verified 500K (`970 tok/s`, `26.4 tok/s` decode, 3/3 needles) & 908K (`614 tok/s`, `17.8 tok/s` decode, 3/3 needles) |
| **When to choose** | **Default for daily coding, chat, agents, and desktop use** | When feeding entire codebases, log dumps, or multi-book documents (>512K tokens) |

## Quickstart

Requires Linux with an NVIDIA RTX 3090 (24 GB VRAM), CUDA 12.8+ driver (570+),
`git`, Python 3.12, and `uv` (or standard `pip`).

```bash
git clone https://github.com/danbunnell/muse-glimmer-1.5-rtx3090.git
cd muse-glimmer-1.5-rtx3090

# 1. Install pinned ExLlamaV3 + TabbyAPI and download pinned 4.0 bpw weights (~16 GB)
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

For full dependency pins, desktop vs. headless notes, and client config, see
[docs/SETUP.md](./docs/SETUP.md).

## Main Learnings

1. **Why 1M context fits in 20.4 GiB VRAM:** Muse Glimmer 1.5 uses a hybrid
   attention design: 48 of its 64 layers use a fixed sliding window, and only 16
   layers keep full global history (with 4 key/value heads). With 4-bit KV cache
   (`Q4`), every extra 512K of context costs only **~1.8 GiB** of VRAM.
2. **ExLlamaV3 + calibrated DFlash-2 is the best overall stack on RTX 3090:**
   Compared to the reference `muse-inference` engine (which ran out of memory at
   262K because of double KV allocation and lacked vision on CUDA) and
   `llama.cpp` (faster short-prompt decode, but ~2x slower prefill), ExLlamaV3
   combines **~3,000 tok/s prefill**, **134–152 tok/s sustained decode**,
   **offloaded vision**, and **1M context** with `<1%` perplexity loss vs BF16.
3. **Calibrated draft quantization beats naive quantization:** Replacing a
   standard 5.0 bpw draft model with Aktor Lab's calibrated 4.0 bpw mixed
   DFlash-2 draft model (`1.59 GiB`) both saved VRAM and increased accepted
   tokens per step, even slightly beating unquantized BF16 draft acceptance.
4. **Why 3-bit weights are slower than 4-bit here (today):** Even though 3.0 bpw
   weights are ~4 GB smaller, DFlash-2 verifies 16 candidate tokens at once
   (`M=16`). On RTX 3090 (Ampere `sm_86`), current 3-bit dequantization kernels
   become integer-math bottlenecked at `M=16` (`27.9 ms` vs `26.0 ms` for 4.0
   bpw). Until Ampere gets dedicated batched 3-bit kernels, **4.0 bpw is both
   higher quality and faster**.
5. **Portability across RTX 3090 machines:** Because 100% of active weights and
   KV cache live on the GPU, performance is almost completely independent of CPU
   or system RAM. A standard 350W 3090 will perform within **~2–4%** on decode
   and **~5–10%** on long prefill compared to our 420W test card.
6. **Hardware ceiling check:** A dense 30B model at 4 bits (~15 GB) must read its
   weights every verification pass. At the RTX 3090's measured ~844 GB/s
   bandwidth, a single 16-token pass takes ~26 ms on target weights (~31.8 ms
   total with the draft model). Hitting 300+ tok/s on a single 3090 requires
   either shrinking target weights to ~2.5–3.0 bpw with faster `M=16` kernels or
   pushing DFlash-2 acceptance from ~5–6 tokens/step toward ~9–10 tokens/step.

## Remaining Areas for More Performance (Estimated Gains)

These areas were not yet exhausted in the baseline setup and represent the
highest-leverage paths for further speedups:

| Opportunity | Target Area | Est. Impact | Tradeoff / Effort |
|---|---|---|---|
| **Pre-seeded hot-vocab draft head** | Draft sampling (`1.76 ms/iter`) | **+3% to +5%** decode (0% target quality loss) | Easy — warm-seed ExLlamaV3's `sparse_head` with top 32K–48K tokens instead of cold start |
| **Batched Ampere `sm_86` 3-bit `M=16` kernel** | Target forward on 3.0 bpw (`27.9 → ~17–19 ms`) | **+20% to +35%** decode (~180–230 tok/s) | High — custom CUDA/PTX kernel; ~2.2% PPL tradeoff vs 4.0 bpw |
| **Multi-branch tree DFlash-2 verification** | Draft acceptance on high-temp prose/reasoning | **+10% to +25%** decode on creative/reasoning prompts | Medium — verify compact 20–24 token tree instead of 15-token chain |
| **Fused `llama.cpp` `gate+up+SiLU` + GPU top-K D2H + fused `dflash2_conv`** | `llama.cpp` runner-up (`31.5 → ~26–27 ms/round`) | **+12% to +18%** decode on `llama.cpp` | Medium — custom CUDA kernels in `ggml-cuda` |
| **RTX 3090 FP32-accum unlock (`gpu-unlock`)** | FlashAttention-2 at very long context | **+0–2%** decode, **+3–8%** @ 32K prefill, **+30–58%** @ 352K–908K prefill | Advanced — kernel-level driver override; only helps long-context prefill |
| **GDDR6X memory overclock (+800 to +1000 MHz)** | All weight-bandwidth-bound decode passes | **+6% to +9%** decode across the board | Hardware-dependent — requires tuning/stability testing per card |

## Detailed Documentation & Receipts

- **[docs/BENCHMARKS.md](./docs/BENCHMARKS.md)** — Full variant test matrix,
  RTX 3090 roofline measurements, 12-quant `sm_86` kernel microbenchmarks, Sybil
  6/6 & 1M needle receipts, and comparisons vs other 27B–35B models.
- **[docs/SETUP.md](./docs/SETUP.md)** — Exact pinned commits/wheels, desktop vs
  headless VRAM notes, 350W vs 420W portability, and client setup.
- **[docs/LLAMA_CPP.md](./docs/LLAMA_CPP.md)** — Runner-up `llama.cpp` Ampere
  setup (`b13499 + PR #35154 + sm86-opt` patch) for lowest TTFT and fastest
  short-prompt decode.
- **[receipts/](./receipts/)** — Raw JSON benchmark and gate verification outputs.
- **[NOTICE.md](./NOTICE.md)** — Independence disclaimer and upstream licenses.
