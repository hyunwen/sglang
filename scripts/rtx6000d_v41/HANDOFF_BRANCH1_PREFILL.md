# Branch 1: Prefill & Direct SWA Hand-off

## Completed
1. **Direct SWA 64-token layout**: Fix bugs in `deepseek_v4_memory_pool.py` and `deepseek_v4.py` where SWA store was blindly using `256` as `page_size` even when direct SWA layout (`SGLANG_OPT_SM120_DIRECT_SWA_KV=1`) reduces physical page size to `64`. We safely pull `token_to_kv_pool.get_swa_key_page_size()` without breaking CPU affinity or HiCache PD guards.
2. **SM120 Sparse-MLA Prefill Kernel**: Added `triton_sparse_mla_prefill.py` inside `sglang/kernels/ops/attention/dsv4/` providing DSV4.1 compat (`D_QK=512, D_V=512`, splitting loads to avoid `D_TAIL=0` error). 
3. **Backend Wiring**: Cleanly toggled inside `deepseek_v4_backend.py` with `envs.SGLANG_OPT_SM120_SPARSE_PREFILL` so that padded heads (like 64) are sliced down to logical `real_heads` prior to Triton kernel dispatch to avoid OOM or wasteful computation.

## Verification & A/B Benchmark (Linux 6000D)
Use the launch script `scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` natively:
```bash
# To verify direct SWA and CPU Affinity:
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=prod \
HOST_RAM_MODE=256g_cpu \
SGLANG_SET_CPU_AFFINITY=1 \
SGLANG_OPT_SM120_DIRECT_SWA_KV=1 \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh

# To verify SM120 Sparse Prefill (A/B Test vs FlashInfer):
SGLANG_OPT_SM120_SPARSE_PREFILL=1 ... (as above)
```
Ensure bounds replay works perfectly: `--enable-decoder-swa-bounded-replay` via `DSpark` (and optionally `--enable-encoder-swa-bounded-replay` which accesses the logical 256-token pages via `compressor_v2.py`).

## Tests
Windows CPU testing via `unittest` runs correctly checking mathematical parity and AST inspection (as we lack GPU context here).