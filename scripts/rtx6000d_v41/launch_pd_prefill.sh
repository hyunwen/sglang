#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Node P (8P Prefill): DeepSeek-V4.1-Flash on 8x RTX PRO 6000D + RDMA Mooncake
# Branch: perf/rtx6000d-v41-rdma
#
# Required env:
#   MODEL_PATH=/models/DeepSeek-V4.1-Flash
#   PREFILL_IP=10.0.0.11
# Optional env:
#   PREFILL_TOPOLOGY=cp8     # cp8 (default, shared Radix Cache) | dp8 (A/B)
#   PORT=30000 BOOTSTRAP_PORT=8998
#   MOE_RUNNER_BACKEND=flashinfer_mxfp4  # +8~20% prefill, -11~19% cold TTFT
#   MEM_FRACTION=0.80        # reserves ~16.8 GiB/GPU for cutlass_fused_moe workspace
#   CHECKSUM=0               # set 1 during initial RDMA Adler-32 burn-in
#   HICACHE_RATIO=           # unset Day-1; on 512 GiB host keep <= 0.5..0.8 if enabled
#   TCP_FALLBACK=0           # set 1 only to isolate RDMA driver issues
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=pd_common.sh
source "${SCRIPT_DIR}/pd_common.sh"

PREFILL_IP="${PREFILL_IP:?Please set PREFILL_IP (reachable by Decode & Router)}"
PORT="${PORT:-30000}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
PREFILL_TOPOLOGY="${PREFILL_TOPOLOGY:-cp8}"
MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-flashinfer_mxfp4}"
MEM_FRACTION="${MEM_FRACTION:-0.80}"
CHUNK_SIZE="${CHUNK_SIZE:-32768}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-32768}"

export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
pd_init_common "8P-PREFILL" "${PREFILL_IP}"
pd_build_common_args

ROLE_ARGS=(
  --disaggregation-mode prefill
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}"
  --tp-size 8
  --moe-runner-backend "${MOE_RUNNER_BACKEND}"
  --cuda-graph-backend-prefill disabled
  --cuda-graph-backend-decode disabled
  --mem-fraction-static "${MEM_FRACTION}"
  --chunked-prefill-size "${CHUNK_SIZE}"
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}"
)

case "${PREFILL_TOPOLOGY}" in
  cp8)
    ROLE_ARGS+=(
      --enable-prefill-cp
      --cp-strategy interleave
    )
    ;;
  dp8)
    if [[ "${FORCE_QUERY_PREFILL_DP_RANK:-0}" == "1" ]]; then
      export SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1
    fi
    ROLE_ARGS+=(
      --attn-dp-size 8
      --enable-dp-lm-head
      --enable-dp-attention-local-control-broadcast
    )
    ;;
  *)
    echo "[8P-PREFILL] ERROR: unknown PREFILL_TOPOLOGY='${PREFILL_TOPOLOGY}' (expected cp8 or dp8)" >&2
    exit 1
    ;;
esac

if [[ -n "${HICACHE_RATIO:-}" ]]; then
  host_gib="$(awk '/MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 512)"
  if (( host_gib <= 540 )) && awk "BEGIN {exit !(${HICACHE_RATIO} > 1.0)}"; then
    echo "[8P-PREFILL] WARNING: HICACHE_RATIO=${HICACHE_RATIO} on ${host_gib} GiB host with 188.8 GiB Engram risks Host OOM! Recommend <= 0.5..0.8." >&2
  fi
  ROLE_ARGS+=(
    --enable-hierarchical-cache
    --hicache-ratio "${HICACHE_RATIO}"
    --hicache-io-backend "${HICACHE_IO_BACKEND:-kernel}"
    --hicache-write-policy "${HICACHE_WRITE_POLICY:-write_back}"
  )
fi

echo "[8P-PREFILL] Topology=${PREFILL_TOPOLOGY} MoE=${MOE_RUNNER_BACKEND} mem=${MEM_FRACTION} chunk=${CHUNK_SIZE} hicache=${HICACHE_RATIO:-off}"
exec python3 -m sglang.launch_server \
  "${PD_COMMON_ARGS[@]}" \
  "${ROLE_ARGS[@]}" \
  "$@"
