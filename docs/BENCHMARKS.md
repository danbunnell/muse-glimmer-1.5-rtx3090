# Detailed Benchmarks, Tested Variants, and Hardware Roofline

All measurements below were collected on a single **NVIDIA RTX 3090 24 GB**
(`sm_86`, 420W stock power cap, headless Linux console, AC power, `<23.4 GiB`
VRAM cap). Raw JSON receipts are preserved in [`../receipts/`](../receipts/).

## 1. Hardware Roofline (`RTX 3090 24 GB`, Measured)

| Metric | Measured Ceiling | Practical Implication |
|---|---|---|
| Device-to-Device HBM bandwidth | **843.6 GB/s** | Hard floor for dense weight streaming per pass (`14.02 GiB / 843.6 GB/s ≈ 17.8 ms` raw HBM floor) |
| FP16 Tensor Core (FP16 accumulate) | **149.0 TFLOPS** | Used automatically by ExLlamaV3 `hgemm_f16acc` for linear prefill projections |
| FP16 Tensor Core (FP32 accumulate) | **82.6 TFLOPS** | Used by FlashAttention-2 (the bottleneck at 352K–908K long-context prefill) |
| INT8 Tensor Core (`dp4a` / `mma`) | **74.9 TOPS** | Used by `exl3_gemv_int8` (`M <= 2`) and `llama.cpp` `mmq-few` (`M <= 24`) |

## 2. Tested Engine & Quantization Matrix (512K & 1M)

| Variant | Engine & Stack | Target + Draft Weights | Context | Peak VRAM | Step Time | Sustained Long-Form tok/s | Code & Prose Decode | Prefill (32K–56K) | Cold Prefill 352K | Vision | Functional Checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **36-exl3-aktor-4bpw-512k (Current Default)** | ExLlamaV3 `1.7.5` wheel / `1.7.4` + `reg-m16-tree16.patch` + TabbyAPI | Aktor `4.0bpw` (`6c8e10a5`) + Aktor `4.0bpw-mixed` DFlash-2 | **512K** | **18.91–18.99 GiB** | **`28.0 ms`** (patched) | **130.9** (stock `1.7.5`) / **234.1** (patched `tree16`) | **305.2** HumanEval / **283.5** GSM8K / **140–204** code / **103–175** prose | **2,322** (@91K) | **1,080–1,082** | Yes (`0.96–1.01s`, calibrated 6-bit, 0 idle VRAM) | **HumanEval-40 40/40, GSM8K-40 39/40, 6/6 PASS (stock & patched)** |
| **35-exl3-opt-rawhead-tree16 (Full Patch Winner)** | ExLlamaV3 `1.7.4` + `exllamav3-sm86-reg-m16-tree16.patch` + TabbyAPI (cu130) | Honkware `4.0bpw` + Aktor `4.0bpw-mixed` DFlash-2 | **512K** | **18.74 GiB** | **`28.0 ms`** | **266.3** (`7,801` tok @ `temp=0.8`) | **307.3** HumanEval / **285.5** GSM8K / **146–290** code / **102–126** prose | **2,626** (@56K) | **1,148** | Yes (`1.09s`, 0 idle VRAM) | **HumanEval-40 39/40, GSM8K-40 40/40, 6/6 stress PASS** |
| `33-exl3-opt-4bpw-aktor-512k` (`sm_86` `reg_m16` only) | ExLlamaV3 `1.7.4` + `exllamav3-sm86-reg-m16.patch` + TabbyAPI (cu130) | Honkware `4.0bpw` + Aktor `4.0bpw-mixed` DFlash-2 | **512K** | **18.63 GiB** | `27.1–27.7 ms` (+16.7%) | 138.8 (15K-tok run) | **179.6** HumanEval / **166.0** GSM8K / 72–101 prose / 203–220 code | **2,685** (@53K) | **1,193** (+20.3%) | Yes (`1.55s`, 0 idle VRAM) | **6/6 PASS** (chat/reason/tools/ctx/speed) |
| **31-exl3-4bpw-aktor-512k (Stock Wheel Winner)** | ExLlamaV3 `1.7.4` + TabbyAPI (cu128 wheel) | Honkware `4.0bpw` + Aktor `4.0bpw-mixed` DFlash-2 | **512K** | **18.65 GiB** | `30.8–32.4 ms` | **134.4** (30s) / **151.5** (full) | 70.4 (`173–198` direct code) | **2,967** (32K) / **2,711** (53K) | **992** | Yes (`1.53s`, 0 idle VRAM) | **6/6 PASS** |
| **32-exl3-4bpw-aktor-1m (1M Winner)** | ExLlamaV3 `1.7.4` + TabbyAPI | Honkware `4.0bpw` + Aktor `4.0bpw-mixed` DFlash-2 | **1M** (`1,049,600`) | **20.43 GiB** | `32.4 ms` (stock) | ~130–150 | 68.8 | **2,953** (32K) | **970** (@500K) | Yes (0 idle VRAM) | 3/3 needles @ 500K & 908K |
| `13-exl3-4bpw-512k` | ExLlamaV3 `1.7.4` + TabbyAPI | Honkware `4.0bpw` + SharkQuant `5.0bpw` DFlash-2 | 512K | 18.65 GiB | ~32.5 ms | 127.0 (30s) / 145.7 (full) | 69.8 | 2,977 (32K) | 996 | Yes | 6/6 PASS |
| `12e-exl3-nodraft` | ExLlamaV3 `1.7.4` + TabbyAPI | Honkware `4.0bpw` (no draft) | 512K | 15.72 GiB | 19.0 ms (`M=1`) | — | 50.8 | 2,853 (32K) | — | Yes | — |
| `30-exl3-3bpw-aktor-512k` | ExLlamaV3 `1.7.4` + TabbyAPI | Aktor `3.0bpw` + Aktor `4.0bpw-mixed` DFlash-2 | 512K | 14.30 GiB | `34.0 ms` (`28.8 ms` patched) | 91.4 (30s) / 148.3 (full) | Up to `253.5` code (patched) | ~2,950 (32K) | — | Yes (BF16) | Slower at `M=16` than 4.0 bpw |
| **21-llama-sm86opt-qad-512k (Runner-Up)** | `llama.cpp` `b13499 + PR #35154 + sm86-opt` | Meta QAD `INT4-Q4_K` + `dflash-INT4-Q4_K` + CPU `mmproj` | 512K | 19.63 GiB | `32.4 ms` | 126.5 (30s) / **169.6** (full) | **109.9** (101.0 avg) | 1,554 (32K) | 741 | Yes (`3.23s`, 0 VRAM) | 5/6 (stochastic tool-code refusal) |
| `20-llama-meta-qad-512k` | `llama.cpp` `b13499 + PR #35154` (stock) | Meta QAD `INT4-Q4_K` + `dflash-INT4-Q4_K` | 512K | 19.63 GiB | ~34.0 ms | — | 97.8 | 1,565 (32K) | — | Yes | — |
| `01-muse-c1-noprefix-512k` | `muse-inference` (stock PyTorch/vLLM-derived) | Meta `INT4-Q4` + DFlash-2 | 128K–262K | OOM @ 262K | — | 112.1 (128K) | — | ~1,300 | OOM | No CUDA vision | Fails 262K+ (2x KV pool realloc) |

### Direct ExLlamaV3 Timing Breakdown (`31-exl3-4bpw-aktor-dflash-512k`)

Direct ExLlamaV3 benchmark (bypassing TabbyAPI HTTP/template overhead) on `4.0 bpw` + `aktor-assistant-4.0bpw-mixed` (`M=16` DFlash-2 verification):
- `boilerplate` prompt: **201.9 tok/s** (`31.75 ms/iter`, `mean_len ≈ 6.41` tokens/step)
- `lru_code` prompt: **173.4 tok/s**
- Per-iteration (`31.75 ms`) breakdown:
  - Target forward (`M=16`, 52 layers): **25.96 ms** (`580 GB/s` effective = 69% of HBM)
  - Draft forward (5 layers): **3.07 ms**
  - Draft `lm_head` + sampling: **1.76 ms**
  - KV commit / rewind: **0.47 ms**
  - Host Python/scheduling overhead: **0.50 ms**

Compare with `3.0 bpw` (`9.83 GiB` weights) on unmodified ExLlamaV3 `1.7.4`:
- At `M=1` (no draft): `exl3_gemv_int8` (`dp4a`) runs in **16.19 ms** (`60.2 tok/s`), beating `4.0 bpw` (`18.96 ms`).
- At `M=16` (DFlash-2): `exl3_gemv_int8` declines `size_m > 2` and falls back to FP16 Tensor Core `exl3_gemm`, where 3-bit `mul1` trellis unpack is INT32-ALU-bound at **27.94 ms** (`378 GB/s`, 45% of HBM) — **2.0 ms slower than 4.0 bpw**.

## 2b. Ampere `sm_86` `M<=16` Kernel Optimization Hill-Climb (`patches/exllamav3-sm86-reg-m16.patch`)

All measurements below used interleaved `C → A → C` controls (`EXL3_REG_M16=0`,
`1`, `0`) with full CUDA graph capture + replay on the same CUDA 13.0 build of
`turboderp-org/exllamav3@v1.7.4` (receipts:
[`../receipts/33-exl3-opt-4bpw-aktor-dflash-512k-eval.json`](../receipts/33-exl3-opt-4bpw-aktor-dflash-512k-eval.json),
[`../receipts/34-exl3-opt-code-prose-bench.json`](../receipts/34-exl3-opt-code-prose-bench.json)):

| Iteration | Optimization | `4.0 bpw` Direct (`ms/iter`) | `3.0 bpw` Direct (`ms/iter`) | Notes |
|---|---|---|---|---|
| Baseline (cu128 wheel) | Stock `exllamav3 v1.7.4` wheel | `31.75 ms` | — | Prebuilt release wheel |
| Baseline (`C`, cu130) | Stock `EXL3_REG_M16=0` | `31.39 / 31.79 ms` (avg `31.59 ms`) | `34.00 / 34.08 ms` (avg `34.04 ms`) | Interleaved control |
| Iter 1 | Register-staged warp-shuffle `M<=16` GEMM (`4 KB` SMEM, FP16-acc + periodic FP32 fold) + 3-bit PTX `FSHF_IMM`/`BFE16_IMM` fix | `29.45 ms` (-2.14 ms) | `31.41 ms` (-2.63 ms) | Eliminated SMEM B staging |
| Iter 2 (diagnosed) | Fused 5-kernel `BC_GatedMLP` with `W4T4 ks=3` | `30.15 ms` (+0.70 ms vs Iter 1) | — | `ks=3` caused wave tail + 7.7 MB partial traffic |
| Iter 3 | Tuned `W4T4 ks=2` fused `gate+up` (`763 GB/s`) + `W2T4 ks=12` `down` + sliced `Q+K+V+G` (`W2T4 ks=8`, `572 GB/s`, 3 vs 12 kernels) | `28.06 ms` (-3.53 ms) | `29.36 ms` (-4.68 ms) | All 52 target layers accelerated |
| **Iter 4 (Final)** | **+ 6-bit direct-epilogue `lm_head` (`757 GB/s`, zero partials) + 3.5-bit draft `reg_m16` kernels** | **`27.24 ms` (-4.35 ms, +16.0%)** | **`28.76 ms` (-5.28 ms, +18.4%)** | **`16/16` exact greedy logit match (`rel_l2 = 0.00275`); `253.5 tok/s` on `3.0 bpw` code** |
| TabbyAPI 512K (`temp=0` HTTP) | Deterministic `C → A → C` over live TabbyAPI `/v1/chat/completions` | `32.4 ms` → **`27.7 ms` (-4.7 ms, +16.8%)** | — | 6/6 checks PASS, Vision `1.55s`, 53K prefill `2,685 tok/s`, 352K prefill `992 → 1,193 tok/s` (+20.3%) |

### Prose vs. Code Decode Breakdown (`4.0 bpw`, Stock vs. `sm_86` Patch)

| Benchmark Harness | Prompt | Stock (`EXL3_REG_M16=0`) | Patched (`EXL3_REG_M16=1`) | Gain |
|---|---|---|---|---|
| Direct ExLlamaV3 (native template, no thinking) | Python LRU Cache + tests (`512` tok) | `198.0 tok/s` (`30.78 ms/step`, `ml=6.10`) | **`219.8 tok/s`** (`27.09 ms/step`, `ml=5.95`) | **+11.0%** |
| Direct ExLlamaV3 (native template, no thinking) | OpenAPI 3.1 YAML (`512` tok) | `173.2 tok/s` (`30.79 ms/step`, `ml=5.33`) | **`202.7 tok/s`** (`27.16 ms/step`, `ml=5.51`) | **+17.0%** |
| Direct ExLlamaV3 (native template, no thinking) | Technical Prose (`512` tok) | `53.8 tok/s` (`31.19 ms/step`, `ml=1.68`) | **`69.7 tok/s`** (`27.30 ms/step`, `ml=1.90`) | **+29.6%** |
| Live TabbyAPI 512K HTTP (default reasoning, `temp=0`) | Python LRU Cache (`768` tok) | `84.4 tok/s` (`32.38 ms/step`, `ml=2.73`) | **`95.5 tok/s`** (`27.72 ms/step`, `ml=2.65`) | **+13.2%** |
| Live TabbyAPI 512K HTTP (default reasoning, `temp=0`) | OpenAPI 3.1 YAML (`768` tok) | `96.7 tok/s` (`32.41 ms/step`, `ml=3.13`) | **`113.2 tok/s`** (`27.79 ms/step`, `ml=3.15`) | **+17.1%** |
| Live TabbyAPI 512K HTTP (default reasoning, `temp=0`) | Technical Prose (`768` tok) | `61.0 tok/s` (`32.42 ms/step`, `ml=1.98`) | **`71.7 tok/s`** (`27.77 ms/step`, `ml=1.99`) | **+17.5%** |
| Live TabbyAPI 512K HTTP (default reasoning, `temp=0`) | Long Essay (`768` tok) | `89.5 tok/s` (`32.50 ms/step`, `ml=2.91`) | **`101.2 tok/s`** (`27.80 ms/step`, `ml=2.81`) | **+13.1%** |

## 2c. DFlash-2 Raw-Head Fix + Lossless 16-Node Tree (`patches/exllamav3-sm86-reg-m16-tree16.patch`)

After saturating `sm_86` HBM bandwidth (~92% peak at `27.2–27.7 ms/step`), we
targeted **accepted tokens per step (`mean_len`)** across two breakthroughs:

1. **Draft `lm_head` logit-scale fix (merged upstream in [`turboderp-org/exllamav3#803`](https://github.com/turboderp-org/exllamav3/pull/803), included in `v1.7.5`):**
   Muse Glimmer 1.5's target `lm_head` applies `pre_scale = 0.196116` (`1/sqrt(26)`)
   and `softcap = 20.0`. Because `DFlash2Config` left `output_multiplier=1.0`
   and `final_logit_softcapping=0.0`, stock ExLlamaV3 fed 5.1x-shrunk unary
   logits into `DFlash2Selector`, letting the unscaled pairwise term dominate
   candidate selection. Bypassing `pre_scale` and `softcap` on draft-only head
   calls gave **+28% to +63%** speedup on `chain-16` alone with zero target
   logit impact.
2. **Lossless 16-node multi-branch tree verification (`EXL3_DFLASH2_TREE=16`, default `T=1.65`):**
   Builds a 16-node probability tree on GPU (`dflash2_selector_tree`, `~153 us`)
   from the existing draft block logits (zero extra draft forward pass), verifies
   it with custom `TREE_MASK` across both graphed SWA-2048 ring layers and eager
   global Q4 layers inside the same `M=16` target pass (`28.0 ms/step`, only
   `+0.3 ms`), and compacts non-contiguous accepted KV rows in place with a
   single race-free CUDA kernel (`compact_kv_rows`).

Full A/B evaluation tables (including HumanEval-40 `39/40` @ `307.3 tok/s`,
GSM8K-40 `40/40` @ `285.5 tok/s`, live HTTP `xhigh`/`low` reasoning, Layer 0
`0.000000` parity, forced SWA-ring/page-boundary compaction, 100% prefix-cache
reuse, and 352K cold needle recall) are documented in
[`./EVALS.md`](./EVALS.md) and
[`../receipts/35-exl3-opt-rawhead-tree16-eval.json`](../receipts/35-exl3-opt-rawhead-tree16-eval.json).

## 3. Full 1M Context Depth & Needle Verification (`32-exl3-4bpw-aktor-dflash-1m`)

Receipt: [`../receipts/14-exl3-4bpw-1m-depth.json`](../receipts/14-exl3-4bpw-1m-depth.json)

| Target Context | Actual Prompt Tokens | Cold Prefill Speed | TTFT | Decode @ Depth | 3-Needle Recall | Peak VRAM | Free VRAM | Max Temp / Power |
|---|---|---|---|---|---|---|---|---|
| **500K** | 498,627 | **970.3 tok/s** | 513.9 s | **26.41 tok/s** | **3/3 exact** | 20,596 MiB (20.11 GiB) | 3,548 MiB | 82°C / 419 W |
| **900K** | 907,893 | **613.6 tok/s** | 1,479.7 s | **17.78 tok/s** | **3/3 exact** | 20,596 MiB (20.11 GiB) | 3,548 MiB | 83°C / 418 W |

## 4. `llama.cpp` `sm_86` 12-Quant Kernel Microbenchmark (`m=4096, k=14336, n=8`)

Measured via `test-backend-ops perf` on RTX 3090 (`sm_86`) to determine why
non-`mmq-few` LUT quants (`iq3_s`, `iq2_xxs`, `mxfp4`, `nvfp4`) lose badly at
speculative verification batch sizes:

| Rank | Quant Type | Latency (`us`) | Relative vs `q4_K` | Notes |
|---|---|---|---|---|
| 1 | `q3_K` | **43.31** | -5.1% (faster) | Only `mmq-few` type faster than `q4_K`, but lower quality on dense 30B |
| 2 | `q4_K` | **45.63** | Baseline | Used by Meta official QAD `INT4-Q4_K` |
| 3 | `iq4_xs` | 46.75 | +2.5% | Slight LUT overhead |
| 4 | `iq4_nl` | 47.98 | +5.2% | — |
| 5 | `iq3_s` | 60.65 | +32.9% | LUT decode bottleneck at `n=8..16` |
| 6 | `q4_0` | 71.99 | +57.8% | Slower path than `q4_K` on `sm_86` |
| 7 | `iq2_xxs` | 78.08 | +71.1% | Heavy LUT decode |
| 8 | `iq3_xxs` | 84.24 | +84.6% | Heavy LUT decode |
| 9 | `mxfp4` | 84.16 | +84.4% | No native FP4 tensor core on `sm_86` |
| 10 | `q2_K` | 98.16 | +115.1% | — |
| 11 | `nvfp4` | 123.09 | +169.8% | Emulated FP4 on Ampere |

## 5. Rejected / Negative Experiments (Do Not Repeat)

- **32-node speculative tree (`reg_m32` + `tree-32`):** Full `M=32` register-staged GEMM (`35.86 → 31.29 ms`) + 32-node tree passed 6/6 parity, but `37.9–40.0 ms/step` (`+37%` step cost vs `tree-16`) only yielded `+0%–17%` `mean_len`, losing decisively to `tree-16` across every workload.
- **NoPE global `BC_Attention` CUDA graph capture:** Profiled at only `0.018 ms/layer` (`0.23 ms/step`, `<0.8%`); skipped to keep the patch minimal.
- **ExLlamaV3 `sparse_draft_head=32768` (both unseeded and BPE-order pre-seeded):** Cold thrashing (-18%), and even BPE-order 16K–48K pre-seeding saw 5–11% miss rates vs the 0.39% breakeven required for DFlash-2 (which calls `lm_head` only once per 15-token block), causing auto-disable.
- **Ampere `INT8 MMA m16n8k32.s8.u8` for `exl3_gemm`:** Compiled cleanly (`err=0.012`), but lost by `1.3–1.7 ms` to our FP16-accum register-staged warp-shuffle kernel (`err=0.00275`) while adding activation quantization error.
- **FP32-accum (`mma.f32.f16.f16.f32`) in `reg_m16`:** Cost `+1.15 ms/iter` (`27.64 → 28.79 ms/iter`) on consumer RTX 3090 due to 2:1 FP32-accum Tensor Core throttling vs FP16-accum with periodic FP32 fold.
- **Coalesced `3x32` 3-bit load / fused 16–32 KB atomic epilogue / single-CTA mega-fused `gate+up` (`156` blocks):** Lower occupancy lost `0.5–1.7 ms` vs the 4 KB SMEM split-K + fused-bridge design.
- **Fusing `dflash2_conv` in `llama.cpp`:** `nsys` profiling showed `dflash2_conv` is only `0.24 ms/round` (<0.8% of `32.43 ms/round`), while `mul_mat_q_few` is `25.06 ms/round` (77%).
- **ExLlamaV3 `dynamic_draft=true`:** `-18%` decode.
- **ExLlamaV3 `kv66` / `kv88`:** `-12%` to `-15%` 32K prefill (`2,390–2,478` vs `2,967 tok/s`) with no material decode gain.
- **ExLlamaV3 `embed_modules=2`:** Degrades DFlash-2 acceptance; Muse Glimmer's DFlash-2 intentionally bypasses `embed_norm` (`embed_modules=1, tap_shift=0` is exact).
- **`llama.cpp` `mmq.cu` cuBLAS FP16 prefill (`ne11 >= 512`):** Hurt `-ub 512` (`1,619 → 1,428 tok/s`, `+716 MiB` VRAM); reverted.
- **`llama.cpp` `--spec-draft-n-max 7` / `11`, `--spec-draft-sampling probabilistic`, `ngram-mod` + `draft-dflash`, `-bs` (`--backend-sampling`), `KLDQ-v4 Q3_K_M`, `dflash-Q4_0`:** All regressed speed or quality vs `Q4_K` + `dflash-Q4_K` (`n-max=15`).
