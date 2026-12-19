# Setup, Pinned Versions, and Portability Guide

## 1. Exact Pinned Software & Weights

### Python & Inference Stack

| Component | Exact Pin | Notes |
|---|---|---|
| Python | `3.12` | Tested on Linux x86_64 |
| PyTorch | `torch==2.10.0+cu128` | Installed from `https://download.pytorch.org/whl/cu128` |
| ExLlamaV3 | `exllamav3==1.7.4+cu128.torch2.10.0` | Prebuilt wheel from `turboderp-org/exllamav3` releases |
| Tokenizers | `tokenizers==0.23.3` | Required by ExLlamaV3 1.7.4 / Muse Glimmer tokenizer |
| TabbyAPI | `theroyallab/tabbyAPI@993867f07e31d85599671e8bc3933ab3a0489fe5` | OpenAI-compatible server with vision offload & DFlash-2 |

### Hugging Face Model Weights (Pinned Revisions)

| Role | Repo & Exact Revision | Size | License |
|---|---|---|---|
| Target (4.0 bpw EXL3 + 6-bit Vision) | `Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw@f489f0bd09682c0f7e3ed1814b4c53614511227d` | 17.78 GB | Apache-2.0 |
| Draft (Calibrated 4.0 bpw mixed DFlash-2) | `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed@8412b274ab5db8d7e8ef2603a87ad240fed26adb` | 1.71 GB | Apache-2.0 |
| Optional Target Drop-In (BF16 Vision, +0.06% PPL delta) | `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw@0212845141565f02b3e7f3a68ce8e451211fc76c` | ~15.1 GB | Apache-2.0 |

## 2. Manual / Custom Installation

If you prefer not to run `./scripts/setup.sh`, the exact steps are:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128

uv pip install --python .venv/bin/python \
  "https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/exllamav3-1.7.4+cu128.torch2.10.0-cp312-cp312-linux_x86_64.whl" \
  tokenizers==0.23.3 pillow huggingface_hub

git clone https://github.com/theroyallab/tabbyAPI.git
git -C tabbyAPI checkout 993867f07e31d85599671e8bc3933ab3a0489fe5
uv pip install --python .venv/bin/python ./tabbyAPI
```

### Optional: Building the Ampere `sm_86` `M<=16` Kernel Patch

The default `./scripts/setup.sh` uses the prebuilt ExLlamaV3 `v1.7.4` wheel for
fast, zero-compiler setup. To unlock an additional **+14% to +16% decode
speedup** on `4.0 bpw` (and **+18% on `3.0 bpw`**) on RTX 3090 / Ampere
(`sm_86`) with zero kernel/driver changes, build `exllamav3@v1.7.4` with
[`../patches/exllamav3-sm86-reg-m16.patch`](../patches/exllamav3-sm86-reg-m16.patch)
(requires CUDA 12.8+ / 13.0 toolkit and GCC 13):

```bash
git clone --branch v1.7.4 --depth 1 https://github.com/turboderp-org/exllamav3.git exllamav3-opt
git -C exllamav3-opt apply ../patches/exllamav3-sm86-reg-m16.patch
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16 \
  .venv/bin/python -m pip install --no-build-isolation --no-deps ./exllamav3-opt
```

The optimized `sm_86` kernels are enabled by default on Ampere (`EXL3_REG_M16=1`)
and can be toggled off at runtime with `EXL3_REG_M16=0` for A/B verification.
All other GPU architectures automatically fall through to stock ExLlamaV3 paths.

Download the pinned snapshots into `./models/`:

```bash
.venv/bin/huggingface-cli download Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw \
  --revision f489f0bd09682c0f7e3ed1814b4c53614511227d \
  --local-dir models/Muse-Glimmer-1.5-30B-exl3-4.0bpw

.venv/bin/huggingface-cli download aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed \
  --revision 8412b274ab5db8d7e8ef2603a87ad240fed26adb \
  --local-dir models/aktor-assistant-4.0bpw-mixed
```

## 3. Portability Across RTX 3090 Machines

Because 100% of active weights and KV cache reside inside the RTX 3090's 24 GB
VRAM, performance does **not** depend on having a high-end CPU, DDR5, or PCIe
Gen 5:

| Machine Difference | Expected Impact vs Reference Numbers |
|---|---|
| **350W FE/reference card vs 420W AIB card** | Decode: **-2% to -4%** (bandwidth-bound). Long prefill (32K–900K): **-5% to -10%** (power/clock-bound). |
| **Older CPU (e.g., Ryzen 5000 / Intel 12th gen) or 32 GB DDR4** | **<1–2%** difference on GPU inference; slightly slower initial model load from disk (~12–15s vs 9–10s). |
| **Desktop GUI active (Wayland/X11/Windows)** | **512K (`18.65 GiB`)** fits comfortably with ~3.5–4.5 GiB left for desktop apps. **1M (`20.43 GiB`)** is tight if browsers/Electron apps consume >2.5 GiB VRAM; use headless or close heavy GPU apps for 1M. |
| **RTX 3090 Ti (24 GB, 1,008 GB/s)** | Expect **+6% to +10%** faster decode and prefill out of the box. |

## 4. Client Configuration (OpenAI-Compatible)

TabbyAPI exposes a standard OpenAI `/v1` API on `http://127.0.0.1:8000/v1` (or
custom `PORT` env var passed to `./scripts/serve.sh`):

- **Base URL:** `http://127.0.0.1:8000/v1`
- **API Key:** any non-empty placeholder (auth is disabled by default for localhost binding)
- **Model ID:** `Muse-Glimmer-1.5-30B-exl3-4.0bpw`
- **Recommended sampling defaults:** `temperature: 0.6` (or `0.0` for deterministic coding/tool tests), `reasoning_effort: "low"` for faster interactive replies or `"medium"`/`"high"` for deep reasoning.
