#!/usr/bin/env bash
# Production Optimized Inkling 2 Mini Server for Fedora 45 (AMD Ryzen AI 9 HX 370 + Radeon 890M gfx1150, 64GB UMA)
# - Vulkan RADV STRIX1 (+60% faster decode than ROCm gfx1150 on Strix Point)
# - 256K (262,144) context window with Q8_0 KV cache (only 8/48 logical layers are global full-attention!)
# - Multimodal Vision (mmproj-F16.gguf) + Pass-2/3 Inner-Loop Control Vector steering (layers 24..47)
# - Optional DSpark speculative decoding: set USE_DSPARK=1

set -euo pipefail

BIN="${INKLING_BIN:-$HOME/inkling2/bin-vulkan/llama-server}"
MODEL="${INKLING_MODEL:-$HOME/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf}"
MMPROJ="${INKLING_MMPROJ:-$HOME/models/inkling2/mmproj-F16.gguf}"
DSPARK="${INKLING_DSPARK:-$HOME/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf}"
CVEC="${INKLING_CVEC:-$HOME/inkling2/adapters/glacier_pass23_cvec.gguf}"
CTX="${INKLING_CTX:-262144}"
PORT="${INKLING_PORT:-8085}"

HOST="${INKLING_HOST:-127.0.0.1}"

ARGS=(
  -m "$MODEL"
  --jinja -ngl 99 -fa on -np 1
  -c "$CTX" -ctk q8_0 -ctv q8_0 -ub 512
  --host "$HOST" --port "$PORT"
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
)

if [[ -f "$MMPROJ" ]]; then
  ARGS+=(--mmproj "$MMPROJ")
fi

if [[ -f "$CVEC" && "${DISABLE_CVEC:-0}" != "1" ]]; then
  ARGS+=(--control-vector "$CVEC" --control-vector-layer-range 24 47)
fi

if [[ "${USE_DSPARK:-0}" == "1" && -f "$DSPARK" ]]; then
  ARGS+=(-md "$DSPARK" --spec-type draft-dspark --spec-draft-n-max 3)
fi

exec "$BIN" "${ARGS[@]}"
