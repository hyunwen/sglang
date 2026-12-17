# Branch 3 Handoff: SM120 `V41_FP4` (`288 B/tok`) Compressed KV Cache (`perf/rtx6000d-v41-fp4-kv`)

## 1. Purpose & Memory Impact on 8× RTX PRO 6000D (SM120)

On SM120, DeepSeek-V4.1-Flash uses `KVLayout.V4` (`584 B/tok`, padded to `585.0 B/tok` for `page_size=256/128/64`) for its main SWA KV pool because FlashInfer's SM120 CUTLASS sparse MLA kernel requires `V4` on the main cache and explicitly rejects `extra_fp4=True` when `model_type` is `DSV4`.

Branch 3 (`perf/rtx6000d-v41-fp4-kv`) enables opt-in **`KVLayout.V41_FP4` (`288.0 B/tok`)** strictly for the large low-ratio compressed KV pools (**`c1` `ratio=1` and `c2` `ratio=2`**) when `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4` is set, while keeping:
- **Default (`SGLANG_DSV4_COMPRESSED_KV_LAYOUT=auto`)**: 100% lossless `KVLayout.V4` across all pools.
- **SWA (`ratio=0`), `c4` (`ratio=4`), `c128` (`ratio=128`), and NextN draft**: `KVLayout.V4` (`584 B/tok`).
- **`c1` (`page_size=256`) and `c2` (`page_size=128`) paged KV pools**: shrink from **`585.0 B/tok` → `288.0 B/tok` (`-50.8%` compressed KV footprint)**, automatically reflected in `DSV4PoolConfigurator._get_paged_kv_bytes_per_token`.

## 2. Architecture & Changed Files

1. **KV Layout & Pool Sizing (`kv_layout.py`, `deepseek_v4_memory_pool.py`)**:
   - `is_valid_kv_layout_pair(kv, extra_kv)` accepts `(KVLayout.V4, KVLayout.V41_FP4)`.
   - `resolve_compressed_kv_layout(KVLayout.V4, compress_ratio, option)` returns `KVLayout.V41_FP4` **only** when `option == "fp4" and compress_ratio in (1, 2)`, preserving `KVLayout.V4` for `compress_ratio in (4, 128)` and `option in (None, "auto", "fp8")`.
   - `select_dsv4_kv_layout()` preserves `"fp4"` when `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4` on non-SM100 GPUs while keeping `"auto"` mapped to `None`.

2. **SM120 Tiled Triton `V41_FP4` Reader (`flash_mla_sm120_triton.py`)**:
   - `_tiled_sparse_v41_fp4_kernel` + `_run_triton_sparse_v41_fp4` read `[num_pages, page_size, 1, 288]` (`stride(0) == page_bytes` padded to 256B):
     - Data section: `page_id * page_bytes + in_page * 256` (`256` packed `uint8` E2M1 bytes; byte `j` holds dim `2j` in `packed & 0xF` and dim `2j+1` in `(packed >> 4) & 0xF`, decoded via bitwise `_e2m1_code_to_fp32` preserving `-0.0`).
     - Scale section: `page_id * page_bytes + page_size * 256 + in_page * 32` (`32` `float8_e4m3fn` scales, group `j // 8`).
   - Accumulates QK dot-products and weighted V sums in `[BLOCK_T, 256]` even/odd halves and calls `tl.interleave` once at final 512-wide BF16 store.
   - Normalized query/index handling supports arbitrary `T >= 1` and `s_q >= 1` (both decode `T <= 64` and DSpark `target_verify` / extend `T > 64`).
   - `_merge_partial_attn` and `_apply_attn_sink` are NaN-safe when either or both branches have `0` valid KV tokens (`lse == -inf`).

3. **Hybrid FlashInfer-SWA + Triton-FP4 & PyTorch Fallback (`flash_mla_sm120.py`)**:
   - **`SGLANG_SM120_FLASHMLA_BACKEND=flashinfer` (default)**:
     - When `_is_v41_fp4_cache(extra_k_cache)` (`extra_k_cache.shape[-1] == 288`) is `True`, both `_flash_mla_flashinfer` (`T <= 64`) and `_flash_mla_sm120_prefill` (`T > 64`, now also passing `d_v=head_dim_v`) invoke FlashInfer `_sparse_mla_sm120_paged_attention` on **SWA ONLY** (`extra_kv_cache=None`, `extra_indices=None`, `extra_topk_length=None`, `attn_sink=None`, `d_v=head_dim_v`).
     - Converts FlashInfer's base-2 `out_lse` to natural log (`out_lse * math.log(2.0)`), runs `_run_triton_sparse_v41_fp4` (natural-log `lse_extra`), merges via `_merge_partial_attn`, and applies `attn_sink` **once** via `_apply_attn_sink`.
     - Uses only ephemeral local tensors (no shared grow-only scratch buffers), making capture & replay safe across CUDA graphs and eager prefill.
   - **`SGLANG_SM120_FLASHMLA_BACKEND=triton`** and **`SGLANG_SM120_FLASHMLA_BACKEND=torch`**:
     - Both dispatch `288 B/tok` caches natively (`_gather_and_dequant` matches `dsv41_kv_quant_reference.dequantize_k_cache_v41_fp4` bit-for-bit).

4. **`deepseek_v4_backend.py` Audit**:
   - Verified zero edits needed in `deepseek_v4_backend.py`:
     - `_low_ratio_compress` (`c1.cuh`, `c2.cuh` -> `store_row_fp4` in `kv_layout.cuh`) and `_low_ratio_write_group` (`fused_store_cache`) already honor `pool.get_extra_key_layout(layer_id) == KVLayout.V41_FP4` using standard `<cuda_fp4.h>` / `<cuda_fp8.h>` intrinsics valid on SM120.
     - `_forward_attention` slices `extra_k_cache` as `[num_pages, extra_page_size, 1, 288]` preserving `stride(0) == bytes_per_page_padded` and passes it to `flash_mla_with_kvcache_sm120`.
     - `_forward_prefill_sparse` calls `dequantize_k_cache_paged_dsv4(..., layout=KVLayout.V41_FP4)` (`is_sm_at_least(9)` is `True` on SM120).

## 3. Enabling & Verification on 8× RTX PRO 6000D (Linux)

```bash
# 1) CPU unit test suite
python3 test/registered/unit/attention/test_dsv4_sm120_fp4_kv.py -v

# 2) Enable V41_FP4 c1/c2 compressed KV cache on 8x RTX PRO 6000D
SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4 \
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=b12x HOST_RAM_MODE=512g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
```

*(Note: `STAGE=fp4kv` preset in `launch_v41_rtx6000d.sh` will be wired cleanly after rebasing onto Branch 2 `perf/rtx6000d-v41-b12x-moe`.)*
