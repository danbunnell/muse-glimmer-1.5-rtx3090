#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-512k}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"

case "$PROFILE" in
  512k|512K)
    CTX=524288
    ;;
  1m|1M|1024k|1024K)
    CTX=1049600
    ;;
  *)
    echo "Usage: $0 [512k|1m]" >&2
    exit 1
    ;;
esac

if [ ! -x "$ROOT/.venv/bin/python" ] || [ ! -f "$ROOT/tabbyAPI/start.py" ]; then
  echo "Environment not initialized. Run ./scripts/setup.sh first." >&2
  exit 1
fi

TMP_CFG="$(mktemp /tmp/muse-exl3-XXXXXX.yaml)"
trap 'rm -f "$TMP_CFG"' EXIT

cat >"$TMP_CFG" <<EOF
network:
  host: ${HOST}
  port: ${PORT}
  disable_auth: true

model:
  model_dir: ${MODELS_DIR}
  model_name: Muse-Glimmer-1.5-30B-exl3-4.0bpw
  max_seq_len: ${CTX}
  cache_size: ${CTX}
  cache_mode: 4,4
  chunk_size: 4096
  vision: true
  vision_offload: true

draft_model:
  draft_model_dir: ${MODELS_DIR}
  draft_model_name: aktor-assistant-4.0bpw-mixed
  draft_cache_mode: 4,4

sampling:
  override_preset: null

logging:
  log_prompt: false
  log_generation_params: false
  log_requests: false
EOF

# Runtime optimization toggles (safely ignored by unpatched stock wheels)
export EXL3_REG_M16="${EXL3_REG_M16:-1}"
export EXL3_DFLASH2_RAW_HEAD="${EXL3_DFLASH2_RAW_HEAD:-1}"
export EXL3_DFLASH2_TREE="${EXL3_DFLASH2_TREE:-16}"

echo "==> Starting Muse Glimmer 1.5 (EXL3 4.0 bpw + DFlash-2, ${PROFILE}, ctx=${CTX}) on http://${HOST}:${PORT}"
cd "$ROOT/tabbyAPI"
exec "$ROOT/.venv/bin/python" start.py --config "$TMP_CFG"
