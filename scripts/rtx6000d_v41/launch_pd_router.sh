#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SGLang 1.0.0 Native PD Router (`sgl-router`) for Wentian 8P + 8D
# Note: sgl-router 1.0 auto-discovers worker roles & bootstrap ports via
# /server_info from --worker-urls. Legacy --pd-disaggregation / --prefill /
# --decode flags were removed and will error at startup.
#
# Usage:
#   PREFILL_IP=10.0.0.11 DECODE_IP=10.0.0.12 bash launch_pd_router.sh
# Optional Coding Agent / count_tokens mode:
#   TOKENIZER_MODE=model MODEL_PATH=/models/DeepSeek-V4.1-Flash \
#   PREFILL_IP=10.0.0.11 DECODE_IP=10.0.0.12 bash launch_pd_router.sh
# ==============================================================================

PREFILL_URL="${PREFILL_URL:-http://${PREFILL_IP:?Please set PREFILL_IP or PREFILL_URL}:${PREFILL_PORT:-30000}}"
DECODE_URL="${DECODE_URL:-http://${DECODE_IP:?Please set DECODE_IP or DECODE_URL}:${DECODE_PORT:-30001}}"
MODEL_ID="${MODEL_ID:-deepseek-v41-flash}"
ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
TOKENIZER_MODE="${TOKENIZER_MODE:-none}"
TIMEOUT_SECS="${TIMEOUT_SECS:-1800}"

ARGS=(
  --model-id "${MODEL_ID}"
  --worker-urls "${PREFILL_URL}" "${DECODE_URL}"
  --host "${ROUTER_HOST}"
  --port "${ROUTER_PORT}"
  --request-timeout-secs "${TIMEOUT_SECS}"
  --stream-idle-timeout-secs "${TIMEOUT_SECS}"
  --stale-request-timeout-secs "${TIMEOUT_SECS}"
  --disable-circuit-breaker
)

case "${TOKENIZER_MODE}" in
  none)
    ARGS+=(--no-tokenizer)
    ;;
  model)
    MODEL_PATH="${MODEL_PATH:?TOKENIZER_MODE=model requires MODEL_PATH matching the servers}"
    ARGS+=(--tokenizer-path "${MODEL_PATH}")
    if [[ "${PREFILL_DP_AWARE:-0}" == "1" ]]; then
      ARGS+=(--policy cache_aware --dp-aware)
    fi
    if [[ "${DISABLE_INPUT_IDS_FORWARDING:-0}" == "1" ]]; then
      ARGS+=(--disable-input-ids-forwarding)
    fi
    ;;
  *)
    echo "[ROUTER] ERROR: unknown TOKENIZER_MODE='${TOKENIZER_MODE}' (expected none or model)" >&2
    exit 1
    ;;
esac

echo "[ROUTER] sgl-router listening on ${ROUTER_HOST}:${ROUTER_PORT} -> prefill=${PREFILL_URL}, decode=${DECODE_URL} (tokenizer=${TOKENIZER_MODE})"
exec sgl-router "${ARGS[@]}" "$@"
