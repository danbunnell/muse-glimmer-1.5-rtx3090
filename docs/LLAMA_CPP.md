# Runner-Up Stack: `llama.cpp` Ampere (`sm86-opt`)

While **ExLlamaV3 + TabbyAPI** is the all-around winner (2x faster prefill,
lower VRAM, cleaner tool-calling pass rate, easy 1M headroom), **`llama.cpp` with our
Ampere `sm86-opt` patch** is a strong alternative if your primary goal is:

- Lowest time-to-first-token (**111.5 ms** vs 236 ms)
- Strong short-context burst decode (**169.6 tok/s** long-form burst avg,
  **161.9 tok/s** on code, **109.9 tok/s** mixed-prompt median)
- Fastest cold server startup (**2.5–5 s** vs 9–10 s)
- Zero Python runtime dependency (pure C++/CUDA binary)

## What `patches/llama-cpp-sm86-opt.patch` Changes

1. **CUDA-graph-safe `mmq-few` `src1_q` cache (`ggml/src/ggml-cuda/mmq-few.cu`):**
   Sibling projections that share the same normalized input tensor (`Q/K/V` in
   attention and `gate/up` in the FFN) reuse the quantized `Q8_1` activation
   buffer instead of re-quantizing `src1` 2–3x per layer. Verified `21/21`
   exact parity in `test-backend-ops`.
2. **Exact fast-path CPU logits pre-filter (`common/sampling.cpp`):** Avoids
   sorting all 202K vocab entries on CPU when `top_k` / `top_p` / `min_p`
   filters leave a tiny candidate set during speculative verification.

## Build Instructions

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout b13499

# Fetch PR #35154 (hybrid Q4_1 / F16 sliding-window KV cache support)
git fetch origin pull/35154/head:pr-35154
git merge --no-edit pr-35154

# Apply Ampere sm86-opt patch from this repo
git apply /path/to/muse-glimmer-1.5-rtx3090/patches/llama-cpp-sm86-opt.patch

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server test-backend-ops -j"$(nproc)"
```

## Download Official QAD GGUF Weights

Pinned revision: `meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa`

```bash
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --local-dir models/meta-gguf
```

## Serve Command (512K Context, 19.63 GiB Peak VRAM)

```bash
./build/bin/llama-server \
  -m models/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft models/meta-gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj models/meta-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --no-mmproj-offload \
  --image-max-tokens 4096 \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  -ngl 999 -ngld 999 -fa on -np 1 \
  -c 524288 \
  -ctk q4_1 -ctv q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  --jinja \
  --host 127.0.0.1 --port 8000
```

> **1M context note:** Changing `-c 524288` to `-c 1048576` loads at **22.55
> GiB** VRAM (headless only — leaves <1.5 GiB headroom). For 1M context,
> ExLlamaV3 (`20.43 GiB`, ~2x faster prefill) is strongly recommended.
