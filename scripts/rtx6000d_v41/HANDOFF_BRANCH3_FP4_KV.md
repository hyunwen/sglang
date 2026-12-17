# Branch 3 Handoff: SM120 `V41_FP4` (`288 B/tok`) Compressed KV Cache (`perf/rtx6000d-v41-fp4-kv`)

## 1. Stack Position & Deterministic Memory Capacity Impact

`perf/rtx6000d-v41-fp4-kv` is **Branch 3** of the 3-branch SM120 stack for **8× RTX PRO 6000D (`TP8 + Attention-DP8 + EP1`)**:
- Base: `perf/rtx6000d-v41-prod` (`7c87b4086a`)
- Branch 1: `perf/rtx6000d-v41-sm120-prefill` (`910018e89d`: CPU affinity, direct `pbs=64` SWA KV store eliminating decode page-split, opt-in Triton sparse MLA prefill)
- Branch 2: `perf/rtx6000d-v41-b12x-moe` (`a04733b8ef`: opt-in `b12x` W4A8_MX MXFP4 MoE with `288 -> 320` N64 repack vs Humming `384`)
- Branch 3: `perf/rtx6000d-v41-fp4-kv` (opt-in `KVLayout.V41_FP4` `288 B/tok` compressed KV cache for `c1`/`c2` + SM120 hybrid FlashInfer-SWA / Triton-FP4 sparse MLA reader)

### Deterministic Byte-Layout & Capacity Math (`DSV4PoolConfigurator`)

On SM120, FlashInfer's CUTLASS sparse MLA kernel requires `KVLayout.V4` on the main SWA cache and rejects `extra_fp4=True` when `model_type` is `DSV4`. Branch 3 keeps SWA (`ratio=0`), `c4` (`ratio=4`), `c128` (`ratio=128`), and NextN draft on lossless `KVLayout.V4`, while shrinking the large low-ratio compressed KV pools (`c1` and `c2`) when `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4`:

| Pool / Ratio | `page_size` | `auto` / `STAGE=prod` (`V4`) | `fp4` / `STAGE=fp4kv` | Delta |
|---|---:|---:|---:|---:|
| SWA (`ratio=0`) | `256` (`64` w/ direct SWA) | `585.0 B/tok` | `585.0 B/tok` (`V4`) | `0%` (lossless) |
| **`c1` (`ratio=1`)** | `256` | `149,760 B/page` (`585.0 B/slot`) | **`73,728 B/page` (`288.0 B/slot`)** | **`-50.8%` KV bytes** |
| **`c2` (`ratio=2`)** | `128` | `74,880 B/page` (`585.0 B/slot`) | **`36,864 B/page` (`288.0 B/slot`)** | **`-50.8%` KV bytes** |
| `c4` (`ratio=4`) | `64` | `37,440 B/page` (`585.0 B/slot`) | `37,440 B/page` (`585.0 B/slot`, `V4`) | `0%` (lossless) |
| `c128` (`ratio=128`) | `2` | `1,728 B/page` (`864.0 B/slot`) | `1,728 B/page` (`864.0 B/slot`, `V4`) | `0%` (lossless) |

Including the `132 B/slot` low-ratio DSA indexer entry (`_compressed_bytes_per_full_token`), per-layer compressed pool cost per full token drops from **`717.0 -> 420.0 B/tok` (`-41.4%`)** on `c1` layers and **`358.5 -> 210.0 B/tok` (`-41.4%`)** on `c2` layers, directly expanding `full_tokens` capacity under `--mem-fraction-static 0.85` (exact token delta and throughput/PPL to be measured on the 8× RTX PRO 6000D Linux host).

## 2. Architecture & Changed Files

1. **KV Layout & Pool Sizing (`kv_layout.py`, `deepseek_v4_memory_pool.py`)**:
   - `is_valid_kv_layout_pair(kv, extra_kv)` accepts `(KVLayout.V4, KVLayout.V41_FP4)`.
   - `resolve_compressed_kv_layout(KVLayout.V4, compress_ratio, option)` returns `KVLayout.V41_FP4` **strictly** when `option == "fp4" and compress_ratio in (1, 2)`, preserving `KVLayout.V4` for `compress_ratio in (4, 128)` (`HiSparseC4DevicePool` compatibility) and `option in (None, "auto", "fp8")`.
   - `select_dsv4_kv_layout()` preserves `"fp4"` when `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4` on non-SM100 GPUs while keeping default `"auto"` mapped to `None` (lossless `V4`), and preserves Branch 1's `get_swa_key_page_size()` (`SGLANG_OPT_SM120_DIRECT_SWA_KV`).

2. **SM120 Tiled Triton `V41_FP4` Reader (`flash_mla_sm120_triton.py`)**:
   - `_tiled_sparse_v41_fp4_kernel` + `_run_triton_sparse_v41_fp4` read `[num_pages, page_size, 1, 288]` (`stride(0) == page_bytes` padded to 256B):
     - Data section: `page_id * page_bytes + in_page * 256` (`256` packed `uint8` E2M1 bytes; byte `j` holds dim `2j` in `packed & 0xF` and dim `2j+1` in `(packed >> 4) & 0xF`, decoded via bitwise `_e2m1_code_to_fp32` preserving `-0.0`).
     - Scale section: `page_id * page_bytes + page_size * 256 + in_page * 32` (`32` `float8_e4m3fn` scales, group `j // 8`).
   - Accumulates QK dot-products and weighted V sums in `[BLOCK_T, 256]` even/odd halves and calls `tl.interleave` once at final 512-wide BF16 store.
   - Supports arbitrary `T >= 1` and `s_q >= 1` (both decode `T <= 64` and DSpark `target_verify` / extend `T > 64`).
   - `_merge_partial_attn` and `_apply_attn_sink` are NaN-safe when either or both branches have `0` valid KV tokens (`lse == -inf`).

3. **Hybrid FlashInfer-SWA + Triton-FP4 & PyTorch Fallback (`flash_mla_sm120.py`)**:
   - **`SGLANG_SM120_FLASHMLA_BACKEND=flashinfer` (default)**:
     - When `_is_v41_fp4_cache(extra_k_cache)` (`extra_k_cache.shape[-1] == 288`) is `True`, both `_flash_mla_flashinfer` (`T <= 64`, SWA-only `num_splits`) and `_flash_mla_sm120_prefill` (`T > 64`, with explicit `d_v=head_dim_v`) invoke FlashInfer `_sparse_mla_sm120_paged_attention` on **SWA ONLY** (`extra_kv_cache=None`, `extra_indices=None`, `extra_topk_length=None`, `attn_sink=None`, `d_v=head_dim_v`).
     - Converts FlashInfer's base-2 `out_lse` to natural log (`out_lse * math.log(2.0)`), runs `_run_triton_sparse_v41_fp4` (natural-log `lse_extra`), merges via `_merge_partial_attn`, and applies `attn_sink` **once** via `_apply_attn_sink`.
     - Uses only ephemeral local tensors (zero host syncs, zero shared grow-only scratch buffers), making CUDA graph capture & replay safe alongside eager prefill.
   - **`SGLANG_SM120_FLASHMLA_BACKEND=triton`** and **`SGLANG_SM120_FLASHMLA_BACKEND=torch`**:
     - Both dispatch `288 B/tok` caches natively (`_gather_and_dequant` matches `dsv41_kv_quant_reference.dequantize_k_cache_v41_fp4` bit-for-bit).

4. **`deepseek_v4_backend.py` & Stacked Branch 1/2 Compatibility**:
   - `_low_ratio_compress` (`c1.cuh`, `c2.cuh` -> `store_row_fp4` in `kv_layout.cuh`) and `_low_ratio_write_group` (`fused_store_cache`) already honor `pool.get_extra_key_layout(layer_id) == KVLayout.V41_FP4` using `<cuda_fp4.h>` / `<cuda_fp8.h>` intrinsics valid on SM120.
   - `_forward_prefill_sparse` calls `dequantize_k_cache_paged_dsv4(..., layout=KVLayout.V41_FP4)` (`is_sm_at_least(9) == True` on SM120), feeding directly into Branch 1's `sparse_mla_prefill_dsv4` when `SGLANG_OPT_SM120_SPARSE_PREFILL=1`.

## 3. Staged Launch, A/B Isolation & Rollback Commands (`launch_v41_rtx6000d.sh`)

```bash
# 0) Run all 3 stacked CPU unit test suites
python3 test/registered/unit/attention/test_dsv4_sm120_prefill_and_direct_swa.py -v
python3 test/registered/unit/moe/test_mxfp4_b12x_moe.py -v
python3 test/registered/unit/attention/test_dsv4_sm120_fp4_kv.py -v

# 1) Full 3-branch stack (Direct SWA + b12x W4A8_MX MoE + V41_FP4 c1/c2 KV)
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=fp4kv HOST_RAM_MODE=512g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh

# 2) Isolate V41_FP4 KV alone against STAGE=prod (keep Humming MoE)
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
MOE_RUNNER_BACKEND=humming STAGE=fp4kv HOST_RAM_MODE=512g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh

# 3) Optional: enable Branch 1 Triton sparse MLA prefill on top of STAGE=fp4kv
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
SGLANG_OPT_SM120_SPARSE_PREFILL=1 STAGE=fp4kv HOST_RAM_MODE=512g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh

# 4) Instant rollback to verified lossless-KV production stack (no git checkout needed)
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=prod HOST_RAM_MODE=512g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
```
