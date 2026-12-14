#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Node D (8D Decode): DeepSeek-V4.1-Flash on 8x RTX PRO 6000D + RDMA Mooncake
# Branch: perf/rtx6000d-v41-rdma
#
# Required env:
#   MODEL_PATH=/models/DeepSeek-V4.1-Flash
#   DECODE_IP=10.0.0.12
# Optional env:
#   PORT=30001
#   MOE_RUNNER_BACKEND=humming     # winning Decode backend (7.38M KV @ 0.85)
#   MEM_FRACTION=0.85
#   EXTRA_SLOTS=80                 # pre-allocated req_to_token slots for KV transfer
#   MAX_BS_DECODE=64
#   MAX_RUNNING_REQS=128
#   CHECKSUM=0                     # match Node P during initial RDMA Adler-32 burn-in
#   STAGE2A_DECODE=0               # keep 0 by default (optional S1a FP8 dp_gather)
#   TCP_FALLBACK=0
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=pd_common.sh
source "${SCRIPT_DIR}/pd_common.sh"

DECODE_IP="${DECODE_IP:?Please set DECODE_IP (reachable by Prefill & Router)}"
PORT="${PORT:-30001}"
MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-humming}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
EXTRA_SLOTS="${EXTRA_SLOTS:-80}"
MAX_BS_DECODE="${MAX_BS_DECODE:-64}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-128}"

export SGLANG_DP_FAST_COLLECTIVE="${SGLANG_DP_FAST_COLLECTIVE:-1}"
export SGLANG_DP_IDLE_INTERVAL_RESET="${SGLANG_DP_IDLE_INTERVAL_RESET:-1}"
export SGLANG_DP_DECODE_PROTECT_CHUNK="${PROTECT_CHUNK:-2048}"
export SGLANG_ENABLE_DP_GATHER_FP8_DECODE="${STAGE2A_DECODE:-0}"

pd_init_common "8D-DECODE" "${DECODE_IP}"
pd_build_common_args

ROLE_ARGS=(
  --disaggregation-mode decode
  --disaggregation-decode-extra-slots "${EXTRA_SLOTS}"
  --tp-size 8
  --attn-dp-size 8
  --enable-dp-lm-head
  --enable-dp-attention-local-control-broadcast
  --moe-runner-backend "${MOE_RUNNER_BACKEND}"
  --enable-decoder-swa-bounded-replay
  --cuda-graph-backend-prefill disabled
  --cuda-graph-backend-decode full
  --cuda-graph-max-bs-decode "${MAX_BS_DECODE}"
  --max-running-requests "${MAX_RUNNING_REQS}"
  --mem-fraction-static "${MEM_FRACTION}"
)

echo "[8D-DECODE] TP8+DP8+EP1 MoE=${MOE_RUNNER_BACKEND} mem=${MEM_FRACTION} max_bs=${MAX_BS_DECODE} extra_slots=${EXTRA_SLOTS}"
exec python3 -m sglang.launch_server \
  "${PD_COMMON_ARGS[@]}" \
  "${ROLE_ARGS[@]}" \
  "$@"
