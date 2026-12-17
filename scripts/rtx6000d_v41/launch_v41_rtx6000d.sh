#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Lenovo Wentian Dual-Socket UPI + 8x RTX PRO 6000D (84GB, SM120, no NVLink)
# DeepSeek-V4.1-Flash Staged Launch Script (SGLang 1.0.0 release)
#
# Usage:
#   MODEL_PATH=/models/DeepSeek-V4.1-Flash \
#   STAGE=stage1 \
#   HOST_RAM_MODE=256g_cpu \
#   bash launch_v41_rtx6000d.sh
#
# Staging ladder (lossless-first -> verified Decode prod -> optional S1a):
#   STAGE=stage0   : Baseline SGLang 1.0.0 config fixes only (Stage 1 toggles disabled)
#   STAGE=stage1   : Pure lossless Stage 1 (perf/rtx6000d-v41-lossless, Humming MoE)
#   STAGE=prod     : Recommended 8x6000D Decode/Agent stack (perf/rtx6000d-v41-prod:
#                    lossless Humming + SM120 fused MXFP4 DSA indexer + FP8 wo_a)
#   STAGE=b12x     : Opt-in SM120/SM121 b12x W4A8_MX MoE (288->320 N=64 repacked
#                    vs Humming 384; same lossless/prod attention & S1a OFF toggles)
#   STAGE=fp4kv    : Full 3-branch SM120 stack (perf/rtx6000d-v41-fp4-kv:
#                    b12x W4A8_MX MoE + V41_FP4 288 B/tok c1/c2 compressed KV;
#                    set MOE_RUNNER_BACKEND=humming STAGE=fp4kv to isolate FP4 KV)
#   STAGE=stage2a  : Optional S1a Decode FP8 dp_gather (perf/rtx6000d-v41-s1a;
#                    decoupled from prefill FP8 gatherv crash, default OFF)
#
# Host RAM transition (189 GB Engram table):
#   HOST_RAM_MODE=256g_cpu  : Today 256 GiB - try per_node memfd after drop_caches
#   HOST_RAM_MODE=256g_nvme : Fallback on 256 GiB if OOM -> xtier NVMe O_DIRECT
#   HOST_RAM_MODE=512g_cpu  : After 512 GiB RAM upgrade -> native per_node + staging
# ==============================================================================

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH (e.g. /data/models/DeepSeek-V4.1-Flash)}"
STAGE="${STAGE:-stage1}"
HOST_RAM_MODE="${HOST_RAM_MODE:-256g_cpu}"

SGLANG_HOST="${SGLANG_HOST:-127.0.0.1}"
SGLANG_PORT="${SGLANG_PORT:-30000}"
PROXY_HOST="${PROXY_HOST:-0.0.0.0}"
PROXY_PORT="${PROXY_PORT:-8000}"
SERVED_MODEL="${SERVED_MODEL:-deepseek-v41-flash}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
# Humming already pads V4.1 TP8 intermediate 288 -> 384 (w13: 576->768, w2: 288->384)
# without cutlass_fused_moe's ~3.84 GiB dynamic workspace, holding 0.85 (6.95M+ KV)
# and winning Decode c<=8. Switch MOE_RUNNER_BACKEND=flashinfer_mxfp4 for future
# Prefill-only 8P PD nodes (+20% Prefill / -11~19% cold TTFT via 288->384 patch).
# STAGE=b12x / STAGE=fp4kv opt into --moe-runner-backend b12x: pads V4.1 TP8
# intermediate 288 -> 320 (n % 128 == 64 -> in-place b12x n64_repack w4a8_mx,
# saving 16.7% padded MoE weight width vs Humming 384). Pass
# MOE_RUNNER_BACKEND=humming STAGE=fp4kv to isolate V41_FP4 KV against STAGE=prod.
if [[ "${STAGE}" == "b12x" || "${STAGE}" == "fp4kv" ]]; then
  MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-b12x}"
else
  MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-humming}"
fi
CHUNK_SIZE="${CHUNK_SIZE:-32768}"
PROTECT_CHUNK="${PROTECT_CHUNK:-2048}"
PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL:-20}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[launch] STAGE=${STAGE} HOST_RAM_MODE=${HOST_RAM_MODE} SGLANG=${SGLANG_HOST}:${SGLANG_PORT} PROXY=${PROXY_HOST}:${PROXY_PORT}"

# ------------------------------------------------------------------------------
# 1. Wentian OS / THP / Memory Diagnostics
# ------------------------------------------------------------------------------
if [[ -w /sys/kernel/mm/transparent_hugepage/shmem_enabled ]]; then
  echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled || true
fi

if command -v cpupower >/dev/null 2>&1; then
  cpupower frequency-set -g performance >/dev/null 2>&1 || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[launch] GPU PCIe/UPI topology:"
  nvidia-smi topo -m || true
fi

# Dual-socket UPI safeguards: disable P2P across socket PHB/SYS unless tested faster;
# uncomment NCCL_P2P_DISABLE=1 or test NCCL_P2P_LEVEL=PHB if cross-socket P2P stalls.
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# Pre-flight memory check for 256 GiB window
if [[ "${HOST_RAM_MODE}" == "256g_cpu" ]]; then
  echo "[launch] 256g_cpu mode: dropping OS page cache before per_node memfd load (189 GB Engram)"
  sync
  if [[ -w /proc/sys/vm/drop_caches ]]; then
    echo 3 > /proc/sys/vm/drop_caches || true
  fi
  free -g || true
fi

# ------------------------------------------------------------------------------
# 2. Core DP8 + TP8 + EP1 & Engram Env Settings
# ------------------------------------------------------------------------------
export SGLANG_DP_USE_GATHERV=1
export SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1

# Stage toggles: isolate stage0 (baseline), stage1 (lossless), stage2a (S1a FP8)
if [[ "${STAGE}" == "stage0" ]]; then
  export SGLANG_DP_FAST_COLLECTIVE=0
  export SGLANG_DP_IDLE_INTERVAL_RESET=0
  export SGLANG_DP_DECODE_PROTECT_CHUNK=0
  export SGLANG_OPT_MHC_POST_TRITON=0
  export SGLANG_ENABLE_DP_GATHER_FP8=0
  export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
  export SGLANG_DSV4_COMPRESSED_KV_LAYOUT=auto
  echo "[launch] Stage 0 BASELINE mode: config fixes only (Stage 1/2A/FP4KV toggles disabled)"
else
  export SGLANG_DP_FAST_COLLECTIVE="${SGLANG_DP_FAST_COLLECTIVE:-1}"
  export SGLANG_DP_IDLE_INTERVAL_RESET="${SGLANG_DP_IDLE_INTERVAL_RESET:-1}"
  export SGLANG_DP_DECODE_PROTECT_CHUNK="${PROTECT_CHUNK}"
  export SGLANG_SM120_MXFP8_CUTLASS_MIN_M="${SGLANG_SM120_MXFP8_CUTLASS_MIN_M:-768}"
  export SGLANG_OPT_MHC_POST_TRITON="${SGLANG_OPT_MHC_POST_TRITON:-1}"
  
  # SM120 Prefill Branch 1 Opt-ins
  export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
  export SGLANG_OPT_SM120_DIRECT_SWA_KV="${SGLANG_OPT_SM120_DIRECT_SWA_KV:-1}"
  export SGLANG_OPT_SM120_SPARSE_PREFILL="${SGLANG_OPT_SM120_SPARSE_PREFILL:-0}" # Default OFF for safe A/B comparison vs FlashInfer

  # SM120 Branch 3 Compressed KV Layout (default lossless auto; STAGE=fp4kv -> V41_FP4 on c1/c2)
  if [[ "${STAGE}" == "fp4kv" ]]; then
    export SGLANG_DSV4_COMPRESSED_KV_LAYOUT="${SGLANG_DSV4_COMPRESSED_KV_LAYOUT:-fp4}"
  else
    export SGLANG_DSV4_COMPRESSED_KV_LAYOUT="${SGLANG_DSV4_COMPRESSED_KV_LAYOUT:-auto}"
  fi

  if [[ "${STAGE}" == "stage2a" ]]; then
    # Decode-only S1a; keep prefill SGLANG_ENABLE_DP_GATHER_FP8=0 (multi-rank OOB crash upstream).
    export SGLANG_ENABLE_DP_GATHER_FP8="${SGLANG_ENABLE_DP_GATHER_FP8:-0}"
    export SGLANG_ENABLE_DP_GATHER_FP8_DECODE="${SGLANG_ENABLE_DP_GATHER_FP8_DECODE:-1}"
    echo "[launch] Stage 2A ENABLED: Packed FP8 dp_gather decode-only (S1a)"
  elif [[ "${STAGE}" == "prod" ]]; then
    export SGLANG_ENABLE_DP_GATHER_FP8=0
    export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
    echo "[launch] PROD mode: Humming MoE + SM120 fused DSA indexer + FP8 wo_a (S1a OFF)"
  elif [[ "${STAGE}" == "b12x" ]]; then
    export SGLANG_ENABLE_DP_GATHER_FP8=0
    export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
    echo "[launch] B12X mode: opt-in b12x W4A8_MX MoE (288->320 N64-repacked vs Humming 384; S1a OFF)"
  elif [[ "${STAGE}" == "fp4kv" ]]; then
    export SGLANG_ENABLE_DP_GATHER_FP8=0
    export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
    echo "[launch] FP4KV mode: V41_FP4 c1/c2 compressed KV (288 B/tok; layout=${SGLANG_DSV4_COMPRESSED_KV_LAYOUT}) + MoE=${MOE_RUNNER_BACKEND} (S1a OFF)"
  else
    export SGLANG_ENABLE_DP_GATHER_FP8=0
    export SGLANG_ENABLE_DP_GATHER_FP8_DECODE=0
    echo "[launch] Stage 1 LOSSLESS mode: all Stage 1 lossless optimizations enabled"
  fi
fi

# Engram placement handling
EXTRA_ARGS=()
if [[ "${DISABLE_CUSTOM_ALL_REDUCE:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-custom-all-reduce)
fi

if [[ "${HOST_RAM_MODE}" == "256g_nvme" ]]; then
  # Optional O_DIRECT NVMe bridge when 256 GiB cannot hold 189 GB memfd + 8 worker RSS.
  # Requires compiling xtier (libxtier_tables.so) and checkpoint on local NVMe SSD.
  XTIER_PATH="${XTIER_DIR:-${SCRIPT_DIR}/xtier}"
  export XTIER_ENGRAM_ROWS=nvme
  export XTIER_ENGRAM_CACHE_GIB="${XTIER_ENGRAM_CACHE_GIB:-4}"
  export XTIER_ENGRAM_PREFETCH="${XTIER_ENGRAM_PREFETCH:-1}"
  export PYTHONPATH="${XTIER_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
  echo "[launch] 256g_nvme fallback (XTIER_DIR=${XTIER_PATH}): ensure xtier tables/hook is built and active."
else
  EXTRA_ARGS+=(--engram-config '{"placement":"cpu","replication":"per_node"}')
fi

# ------------------------------------------------------------------------------
# 3. Start Prefix-Sticky Multi-Protocol Proxy (Chat/Messages/Responses/Completions)
# ------------------------------------------------------------------------------
PROXY_PID=""
SGLANG_PID=""
cleanup() {
  if [[ -n "${SGLANG_PID}" ]]; then
    kill "${SGLANG_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${PROXY_PID}" ]]; then
    kill "${PROXY_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${ENABLE_STICKY_PROXY:-1}" == "1" ]]; then
  python3 "${SCRIPT_DIR}/dp_sticky_proxy.py" \
    --host "${PROXY_HOST}" \
    --port "${PROXY_PORT}" \
    --backend-host "${SGLANG_HOST}" \
    --backend-port "${SGLANG_PORT}" \
    --dp-size 8 &
  PROXY_PID=$!
fi

# ------------------------------------------------------------------------------
# 4. Launch SGLang 1.0.0 Server (TP8 + Attention-DP8 + EP1)
# ------------------------------------------------------------------------------
python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL}" \
  --host "${SGLANG_HOST}" \
  --port "${SGLANG_PORT}" \
  --tp-size 8 \
  --attn-dp-size 8 \
  --ep-size 1 \
  --enable-dp-lm-head \
  --enable-dp-attention-local-control-broadcast \
  --fp8-gemm-backend flashinfer_cutlass \
  --moe-runner-backend "${MOE_RUNNER_BACKEND}" \
  --mem-fraction-static "${MEM_FRACTION}" \
  --chunked-prefill-size "${CHUNK_SIZE}" \
  --prefill-decode-interval "${PREFILL_DECODE_INTERVAL}" \
  --reasoning-parser deepseek-v41 \
  --tool-call-parser deepseekv41 \
  "${EXTRA_ARGS[@]}" \
  "$@" &
SGLANG_PID=$!
wait "${SGLANG_PID}"
