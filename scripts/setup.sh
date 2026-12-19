#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EXL3_WHL="https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/exllamav3-1.7.4+cu128.torch2.10.0-cp312-cp312-linux_x86_64.whl"
TABBY_COMMIT="993867f07e31d85599671e8bc3933ab3a0489fe5"
TARGET_REPO="Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw"
TARGET_REV="f489f0bd09682c0f7e3ed1814b4c53614511227d"
DRAFT_REPO="aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
DRAFT_REV="8412b274ab5db8d7e8ef2603a87ad240fed26adb"

MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

echo "==> Setting up Python 3.12 virtualenv in $ROOT/.venv"
if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv --python 3.12 .venv
  PIP_INSTALL=(uv pip install --python .venv/bin/python)
else
  [ -d .venv ] || python3.12 -m venv .venv
  PIP_INSTALL=(.venv/bin/pip install)
fi

echo "==> Installing pinned PyTorch 2.10.0+cu128"
"${PIP_INSTALL[@]}" --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128

echo "==> Installing pinned ExLlamaV3 1.7.4 wheel + tokenizer/vision deps"
"${PIP_INSTALL[@]}" "$EXL3_WHL" tokenizers==0.23.3 pillow huggingface_hub

echo "==> Cloning/pinning TabbyAPI ($TABBY_COMMIT)"
if [ ! -d tabbyAPI/.git ]; then
  git clone https://github.com/theroyallab/tabbyAPI.git tabbyAPI
fi
git -C tabbyAPI fetch --quiet origin || true
git -C tabbyAPI checkout --quiet "$TABBY_COMMIT"
"${PIP_INSTALL[@]}" -r tabbyAPI/requirements.txt

if [ "$SKIP_DOWNLOAD" != "1" ]; then
  mkdir -p "$MODELS_DIR"
  echo "==> Downloading pinned target weights ($TARGET_REPO @ ${TARGET_REV:0:12})"
  .venv/bin/python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${TARGET_REPO}",
    revision="${TARGET_REV}",
    local_dir="${MODELS_DIR}/Muse-Glimmer-1.5-30B-exl3-4.0bpw",
)
snapshot_download(
    repo_id="${DRAFT_REPO}",
    revision="${DRAFT_REV}",
    local_dir="${MODELS_DIR}/aktor-assistant-4.0bpw-mixed",
)
PY
fi

echo "==> Setup complete! Start the server with:"
echo "    ./scripts/serve.sh 512k"
echo "    ./scripts/serve.sh 1m"
