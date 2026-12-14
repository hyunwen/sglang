#!/usr/bin/env bash
# Shared OS, Mooncake RDMA, and DeepSeek-V4.1 prod setup for Wentian PD roles.
# Sourced by launch_pd_prefill.sh and launch_pd_decode.sh.

pd_init_common() {
  local role="$1"
  local node_ip="$2"

  MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH (e.g. /data/models/DeepSeek-V4.1-Flash)}"
  SERVED_MODEL="${SERVED_MODEL:-deepseek-v41-flash}"
  IB_MAP_FILE="${IB_MAP_FILE:-/etc/sglang/ib_map.json}"

  if [[ ! -f "${IB_MAP_FILE}" ]]; then
    echo "[${role}] ERROR: IB device map '${IB_MAP_FILE}' not found." >&2
    echo "[${role}] Run 'bash $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/rdma_preflight.sh --write-map ${IB_MAP_FILE}' after verifying NUMA <-> mlx5 affinity." >&2
    return 1
  fi

  # OS & UPI safeguards
  ulimit -l unlimited || echo "[${role}] WARNING: failed to raise ulimit -l; RDMA memlock may fail." >&2
  if [[ -w /sys/kernel/mm/transparent_hugepage/shmem_enabled ]]; then
    echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled || true
  fi
  if command -v cpupower >/dev/null 2>&1; then
    cpupower frequency-set -g performance >/dev/null 2>&1 || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[${role}] GPU PCIe/UPI topology:"
    nvidia-smi topo -m || true
  fi

  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
  # Keep intra-node TP8/DP8 collectives on local PCIe/PHB; do NOT hairpin via RDMA.
  export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"

  # Mooncake cross-node KV transfer
  export SGLANG_HOST_IP="${node_ip}"
  export MC_TCP_BIND_ADDRESS="${node_ip}"
  export MC_ENABLE_DEST_DEVICE_AFFINITY="${MC_ENABLE_DEST_DEVICE_AFFINITY:-1}"
  unset SGLANG_MOONCAKE_CUSTOM_MEM_POOL MC_FORCE_MNNVL

  if [[ "${TCP_FALLBACK:-0}" == "1" ]]; then
    export MOONCAKE_PROTOCOL=tcp
    export MC_FORCE_TCP=1
    echo "[${role}] WARNING: TCP_FALLBACK=1 active (MOONCAKE_PROTOCOL=tcp MC_FORCE_TCP=1)."
  else
    export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-rdma}"
    unset MC_FORCE_TCP || true
  fi

  export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER="${SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER:-1}"
  export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-600}"
  export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}"

  # V4.1 prod + PD safety invariants
  # Direct SWA 64-token KV layout is rejected under PD & HiCache.
  export SGLANG_OPT_SM120_DIRECT_SWA_KV=0
  export SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING="${SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING:-1}"
  export SGLANG_DP_USE_GATHERV="${SGLANG_DP_USE_GATHERV:-1}"
  export SGLANG_OPT_MHC_POST_TRITON="${SGLANG_OPT_MHC_POST_TRITON:-1}"
  export SGLANG_SM120_MXFP8_CUTLASS_MIN_M="${SGLANG_SM120_MXFP8_CUTLASS_MIN_M:-768}"
  export SGLANG_SM120_FUSED_INDEXER="${SGLANG_SM120_FUSED_INDEXER:-1}"
  export SGLANG_DSV41_WO_A_TRITON="${SGLANG_DSV41_WO_A_TRITON:-1}"
  # Prefill FP8 gatherv crashes when >=2 DP ranks hold data; keep disabled.
  export SGLANG_ENABLE_DP_GATHER_FP8=0

  echo "[${role}] NODE_IP=${node_ip} PORT=${PORT} IB_MAP=${IB_MAP_FILE} PROTO=${MOONCAKE_PROTOCOL} GID=${MC_GID_INDEX:-auto}"
  if command -v free >/dev/null 2>&1; then
    free -g || true
  fi
}

pd_build_common_args() {
  PD_COMMON_ARGS=(
    --model-path "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL}"
    --trust-remote-code
    --host 0.0.0.0
    --port "${PORT}"
    --disaggregation-transfer-backend mooncake
    --disaggregation-ib-device "${IB_MAP_FILE}"
    --ep-size 1
    --engram-config '{"placement":"cpu","replication":"per_node"}'
    --dsv4-attn-backend "${DSV4_ATTN_BACKEND:-flashmla}"
    --fp8-gemm-backend flashinfer_cutlass
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE:-5}"
    --disable-custom-all-reduce
    --reasoning-parser deepseek-v41
    --tool-call-parser deepseekv41
    --watchdog-timeout "${WATCHDOG_TIMEOUT:-3600}"
  )

  if [[ -n "${DSPARK_LM_HEAD_DTYPE:-}" ]]; then
    PD_COMMON_ARGS+=(--speculative-dspark-lm-head-dtype "${DSPARK_LM_HEAD_DTYPE}")
  fi
  if [[ "${CHECKSUM:-0}" == "1" ]]; then
    PD_COMMON_ARGS+=(--disaggregation-enable-kv-checksum)
  fi
}
