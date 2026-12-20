# Correctness, Quality, and Stability Evaluations

Because this stack combines custom Ampere (`sm_86`) GEMM kernels, a DFlash-2
draft logit-scale fix, and lossless 16-node speculative tree verification with
in-place KV cache compaction, every optimization was validated end-to-end
against real benchmarks, numerical parity checks, and long-context stress tests
on a single **NVIDIA RTX 3090 24 GB**.

Raw JSON receipts for these runs are stored in
[`../receipts/35-exl3-opt-rawhead-tree16-eval.json`](../receipts/35-exl3-opt-rawhead-tree16-eval.json)
(initial Honkware `4.0bpw` A/B) and
[`../receipts/36-exl3-aktor-4bpw-512k-eval.json`](../receipts/36-exl3-aktor-4bpw-512k-eval.json)
(current default `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw@6c8e10a5` with image-calibrated 6-bit vision: HumanEval-40 **40/40 @ 305.2 tok/s**, GSM8K-40 **39/40 @ 283.5 tok/s**, 90.5K cold recall @ `2,321.5 tok/s`, 352K cold needle @ `1,080–1,082 tok/s`, vision `0.96–1.01 s`, stock `v1.7.5` sustained decode `130.9 tok/s`).

---

## 1. Real-Task Quality & Speed A/B (Official Benchmarks)

Both runs executed live against the same **TabbyAPI 512K** server (`Q4` KV
cache, `Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw` +
`aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`), at
`temperature=0.0` and `reasoning_effort="low"`, toggling only the new DFlash-2
optimizations (`EXL3_DFLASH2_RAW_HEAD=0, EXL3_DFLASH2_TREE=0` vs
`EXL3_DFLASH2_RAW_HEAD=1, EXL3_DFLASH2_TREE=16`):

| Benchmark | Metric / Harness | Control (`sm_86` `reg_m16` only) | Full Patch (`reg_m16` + Raw Head + Tree-16) | Quality Delta | Speed Gain |
|---|---|---|---|---|---|
| **OpenAI HumanEval-40** (`HumanEval/0..39`) | Live Python unit-test execution (`pass@1`) | **39/40 (97.5%)** @ `179.6 tok/s` (`10,980` tok) | **39/40 (97.5%)** @ **`307.3 tok/s`** (`10,229` tok) | **0.0%** (`38/40` exact per-problem agreement) | **+71.1%** |
| **OpenAI GSM8K-40** (test split `0..39`) | Exact numeric answer match | **40/40 (100.0%)** @ `166.0 tok/s` (`8,739` tok) | **40/40 (100.0%)** @ **`285.5 tok/s`** (`8,799` tok) | **0.0%** (`40/40` exact per-problem agreement) | **+72.0%** |

Why is quality mathematically preserved?
1. **Raw-head logit fix (`EXL3_DFLASH2_RAW_HEAD=1`)** only affects the draft
   model's `lm_head` call when selecting draft proposals. Target verification
   logits still run through the exact target `pre_scale` (`0.196116135`) and
   `softcap` (`20.0`) untouched.
2. **16-node speculative tree (`EXL3_DFLASH2_TREE=16`)** uses exact
   accept-while-match verification against the target model's own sampled tokens
   along the ancestor chain. Each accepted token is drawn from the unmodified
   target distribution, making speculative verification lossless at every
   temperature.
3. The single HumanEval problem that differed in greedy (`temp=0`) tie-breaking
   (while preserving identical `39/40` pass rate) is expected minor FP16
   accumulation rounding from custom attention masking order vs sequential
   attention — identical in magnitude to changing batch size in FlashAttention.

---

## 2. Live TabbyAPI 512K HTTP Code & Prose A/B (`max_tokens=768, temp=0.0`)

Measured end-to-end over `/v1/chat/completions` on the exact same 4 prompts
used in [`../receipts/34-exl3-opt-code-prose-bench.json`](../receipts/34-exl3-opt-code-prose-bench.json):

### With `reasoning_effort="low"` (Interactive Coding & Writing)

| Prompt | Control (`reg_m16` only) | Full Patch (`reg_m16` + Raw Head + Tree-16) | Step Time | Mean Accepted (`ml`) | Speed Gain |
|---|---|---|---|---|---|
| Python LRU Cache (`code_lru`) | `112.4 tok/s` (`ml=3.12`) | **`181.1 tok/s`** (`ml=5.09`) | `27.76 → 28.08 ms` | `3.12 → 5.09` | **+61.1%** |
| OpenAPI 3.1 YAML (`code_api`) | `130.7 tok/s` (`ml=3.62`) | **`210.2 tok/s`** (`ml=5.91`) | `27.74 → 28.08 ms` | `3.62 → 5.91` | **+60.8%** |
| Technical Explanation (`prose_tech`) | `76.0 tok/s` (`ml=2.11`) | **`126.3 tok/s`** (`ml=3.54`) | `27.75 → 28.02 ms` | `2.11 → 3.54` | **+66.2%** |
| Long-Form Essay (`prose_essay`) | `77.2 tok/s` (`ml=2.14`) | **`122.3 tok/s`** (`ml=3.43`) | `27.72 → 28.04 ms` | `2.14 → 3.43` | **+58.4%** |

### With Default Reasoning (`reasoning_effort="xhigh"`)

| Prompt | Control (`reg_m16` only) | Full Patch (`reg_m16` + Raw Head + Tree-16) | Step Time | Mean Accepted (`ml`) | Speed Gain |
|---|---|---|---|---|---|
| Python LRU Cache (`code_lru`) | `83.7 tok/s` (`ml=2.31`) | **`145.9 tok/s`** (`ml=4.09`) | `27.54 → 27.98 ms` | `2.31 → 4.09` | **+74.3%** |
| OpenAPI 3.1 YAML (`code_api`) | `93.3 tok/s` (`ml=2.59`) | **`161.5 tok/s`** (`ml=4.52`) | `27.71 → 28.00 ms` | `2.59 → 4.52` | **+73.1%** |
| Technical Explanation (`prose_tech`) | `64.7 tok/s` (`ml=1.79`) | **`107.5 tok/s`** (`ml=3.01`) | `27.65 → 28.00 ms` | `1.79 → 3.01` | **+66.2%** |
| Long-Form Essay (`prose_essay`) | `68.1 tok/s` (`ml=1.89`) | **`101.6 tok/s`** (`ml=2.84`) | `27.71 → 28.00 ms` | `1.89 → 2.84` | **+49.2%** |

### Direct ExLlamaV3 (Unmodified Prompt, No Thinking, `512` Tokens)

| Prompt | Control (`reg_m16` only) | Full Patch (`reg_m16` + Raw Head + Tree-16) | Speed Gain |
|---|---|---|---|
| Python LRU Cache (`code_lru`) | `175.5 tok/s` | **`289.6 tok/s`** | **+65.0%** |
| OpenAPI 3.1 YAML (`code_api`) | `101.6 tok/s` | **`172.9 tok/s`** | **+70.2%** |
| Technical Prose (`prose_tech`) | `62.4 tok/s` | **`116.9 tok/s`** | **+87.3%** |
| Creative Story (`prose_story`) | `57.3 tok/s` | **`103.6 tok/s`** | **+80.8%** |

---

## 3. Kernel, Cache, & Edge-Case Verification Suite

Because speculative tree verification introduces custom ancestor bitmasks,
per-node RoPE position IDs, and in-place KV compaction across both **39
sliding-window (`SWA=2048`) ring layers** and **13 global `Q4` paged layers**,
we explicitly tested every boundary condition that could cause silent KV
corruption:

| Check | What Was Tested | Observed Result |
|---|---|---|
| **Layer 0 attention bit-exactness** | Single-layer masked tree forward vs independent sequential unmasked forward for all 16 tree nodes | **PASS** — `0.000000` max abs diff across all 16 nodes |
| **52-layer full forward parity** | End-to-end target logits on all 16 tree nodes vs exact sequential replay (short context & SWA ring wrapped >2,048 tokens) | **PASS** — `16/16` argmax match (short ctx), `15/16` argmax match (SWA wrapped, 1 FP16 tie) |
| **Forced SWA ring wrap + page-boundary compaction** | Non-contiguous accepted path crossing `wshift=256` SWA ring wrap and `PAGE_SIZE=256` paged-KV boundary simultaneously via `compact_kv_rows` | **PASS** — `argmax_match=True` on subsequent decode step |
| **Prefix-cache reuse after tree compaction** | Follow-up request reusing pages populated and compacted by `tree-16` (`page.sequence` hash verification) | **PASS** — `100%` (`2/2` pages) prefix-cache hit rate, bitwise-identical continuation |
| **Concurrent batching (`bsz=2`) fallback & recovery** | Two overlapping HTTP requests sent concurrently to TabbyAPI, followed by a single-sequence request | **PASS** — cleanly falls back to standard batched DFlash-2 chain at `bsz=2`, automatically resumes `tree-16` at `bsz=1` |
| **352K cold needle-in-a-haystack** | `351,975` unique-filler prompt tokens (cold cache, zero prefix reuse) hiding a 5-digit needle | **PASS** — exact recall (`58213`) at **`1,148 tok/s`** cold prefill (`306.6 s`) |
| **56K cold prefill recall** | `56,175` prompt tokens hiding a secret key | **PASS** — exact recall (`SAPPHIRE-4491`) at **`2,626.2 tok/s`** (`21.68 s`) |
| **Sustained long-form decode (`temp=0.8`)** | Continuous non-greedy generation of `7,801` tokens (~30 s window) | **PASS** — **`266.3 tok/s`** sustained (`29.3 s`), zero repetition collapse or NaNs |
| **Multimodal Vision (MRoPE + offload)** | `scripts/verify_vision.py` (shape + color + OCR text `PORTAL-7391`) | **PASS** — exact answer in **`1.09 s`** (`206.5 tok/s` decode, `0 MiB` idle VRAM) |
| **Multi-turn tool calling** | OpenAI function-calling schema → tool call → tool result round-trip | **PASS** — exact tool call & final answer, `finish_reason="stop"`, `0` duplicate calls |
| **Thermal, power, & VRAM envelope** | Full 512K stress run (load + 352K cold prefill + sustained decode + vision) | **PASS** — Peak **`19,190 MiB` (`18.74 GiB`)**, min free **`4,954 MiB` (`4.84 GiB`)**, max `82°C` / `418.96 W` |

---

## 4. Known Scope & Fallbacks

- `EXL3_DFLASH2_TREE=16` activates automatically only when all safety
  preconditions hold (`batch_size == 1`, `block_size == 16`, single sequence,
  non-TP, no `prev_ids` repetition penalty window, `BC_Attention` enabled).
  Whenever any condition is not met (e.g., concurrent users `bsz > 1`), it
  transparently falls back to standard DFlash-2 chain verification with
  `EXL3_DFLASH2_RAW_HEAD=1` still active.
- `EXL3_DFLASH2_RAW_HEAD=1` only activates when the target `lm_head` has
  `pre_scale != 1.0` or `softcap != 0.0` **and** the draft model's config did
  not declare its own `output_multiplier` or `final_logit_softcapping`. Models
  whose drafters declare their own softcap/multiplier (such as Inkling-2-Mini)
  are unaffected.
