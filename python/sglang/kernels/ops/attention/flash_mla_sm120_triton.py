"""SM120-optimized Triton FlashMLA sparse decode kernel — Tiled V2.

Replaces V1's serial token loop with a tiled vectorized approach:
  1. BLOCK_T tokens loaded simultaneously via 2D gather (vs 1-at-a-time)
  2. All BLOCK_T QK scores computed at once via vectorized mul-reduce
  3. V accumulation via vectorized weighted sum across BLOCK_T tokens
  4. Online softmax operates on tile-level maxima (fewer rescales)

Supports two paged KV cache layouts on SM120:
- DSv4 (`KVLayout.V4`, 584 B/token: 576 B data + 8 B UE8M0 scales):
    Data section: [0:448] FP8 nope | [448:576] BF16 rope (64 values = 128 bytes)
    Scale section: [page_size*576 + offset*8 : +7] UE8M0 scales (7 groups of 64)
- DSv4.1 FP4 (`KVLayout.V41_FP4`, 288 B/token: 256 B packed E2M1 + 32 B E4M3 scales):
    Data section: [0:256] packed E2M1 nibbles (byte j holds dim 2j low, 2j+1 high)
    Scale section: [page_size*256 + offset*32 : +32] float8_e4m3fn scales (per 16 dims)

Target: RTX PRO 6000 (SM120, 188 SMs, 99KB SMEM, ~1.5 TB/s GDDR7, 96MB L2)
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

LOG2E = tl.constexpr(1.4426950408889634)

# DSv4 (V4, 584 B/tok) KV cache layout constants
_NOPE_DIM = 448
_ROPE_DIM = 64
_D = _NOPE_DIM + _ROPE_DIM  # 512
_TOKEN_DATA_STRIDE = 576  # bytes per token in data section
_SCALE_STRIDE = 8  # bytes per token in scale section

# DSv4.1 FP4 (V41_FP4, 288 B/tok) KV cache layout constants
_V41_FP4_DATA_BYTES = 256  # 512 E2M1 values packed 2 per byte
_V41_FP4_SCALE_BYTES = 32  # 32 E4M3 scales (1 per 16 values)
_V41_FP4_BPT = _V41_FP4_DATA_BYTES + _V41_FP4_SCALE_BYTES  # 288


@triton.jit
def _e2m1_code_to_fp32(code):
    # The 4-bit e2m1 code: bit 3 is the sign, bits 0-2 index into
    # [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    m = code & 7
    e = m >> 1
    f = (m & 1).to(tl.float32)
    mag = tl.where(
        e == 0, 0.5 * f, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * f)
    )
    # Set the sign bit directly: a negated zero must stay -0.0 (code 0x8).
    sign = (code & 8).to(tl.int32) << 28
    return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_T": 16}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_T": 32}, num_warps=8, num_stages=2),
    ],
    key=["topk_rounded"],
)
@triton.jit
def _tiled_sparse_decode_kernel(
    # Q: [T, H, D] bf16
    Q_ptr,
    # Paged KV cache — three typed views of same underlying memory
    cache_fp8_ptr,  # float8_e4m3fn flat (1 byte/elem) — for nope
    cache_uint8_ptr,  # uint8 flat (1 byte/elem) — for scales
    cache_bf16_ptr,  # bfloat16 flat (2 bytes/elem) — for rope
    # Indices: [T, topk] int32
    indices_ptr,
    # Valid lengths: [T] int32
    topk_len_ptr,
    # Output: [T, H, D] bf16 and LSE: [T, H] float32
    O_ptr,
    LSE_ptr,
    # Scalars
    sm_scale: tl.float32,
    page_size: tl.int32,
    page_bytes: tl.int64,
    scale_section_off: tl.int64,  # page_size * 576
    H: tl.int32,
    topk: tl.int32,
    topk_rounded: tl.int32,  # for autotune key
    has_topk_len: tl.constexpr,
    # Strides
    stride_qb: tl.int64,
    stride_qh: tl.int64,
    stride_ob: tl.int64,
    stride_oh: tl.int64,
    stride_ib: tl.int64,  # indices query-row stride
    # Constexprs
    NOPE_PAD: tl.constexpr,  # 512 (padded from 448)
    ROPE_DIM: tl.constexpr,  # 64
    NOPE_DIM_RT: tl.int32,  # 448 (runtime, for masking)
    BLOCK_T: tl.constexpr,  # tokens per tile (16 or 32)
):
    """Tiled sparse decode for V4 (584 B/tok): vectorized gather + QK + softmax + V.

    Grid: (T, H) — one block per (query_token, head) pair.
    Each block processes all topk tokens in tiles of BLOCK_T.
    """
    bid = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1).to(tl.int64)

    # ---- Load Q for this (query, head) ----
    q_base = bid * stride_qb + hid * stride_qh
    nope_offs = tl.arange(0, NOPE_PAD)  # [512]
    nope_mask = nope_offs < NOPE_DIM_RT  # [512], True for [0:448]
    rope_offs = tl.arange(0, ROPE_DIM)  # [64]

    q_nope = tl.load(Q_ptr + q_base + nope_offs, mask=nope_mask, other=0.0)
    q_nope = q_nope.to(tl.float32) * sm_scale
    q_rope = tl.load(Q_ptr + q_base + NOPE_DIM_RT + rope_offs)
    q_rope = q_rope.to(tl.float32) * sm_scale

    # ---- Valid token count ----
    valid_topk = topk
    if has_topk_len:
        valid_topk = tl.load(topk_len_ptr + bid).to(tl.int32)
        valid_topk = tl.minimum(tl.maximum(valid_topk, 0), topk)

    # ---- Online softmax state (base-2 math for SM120 efficiency) ----
    m_i: tl.float32 = -1e30
    l_i: tl.float32 = 0.0
    acc_nope = tl.zeros([NOPE_PAD], dtype=tl.float32)
    acc_rope = tl.zeros([ROPE_DIM], dtype=tl.float32)

    # ---- Precompute constant index vectors ----
    group_ids = (nope_offs // 64).to(tl.int64)  # [NOPE_PAD], scale group for each dim
    t_offs = tl.arange(0, BLOCK_T)  # [BLOCK_T], token offsets within tile

    # ---- Process tokens in tiles of BLOCK_T ----
    for tile_start in range(0, topk, BLOCK_T):
        t_idx = tile_start + t_offs  # [BLOCK_T], global token indices
        t_in_bounds = t_idx < topk  # bounds for index load
        t_valid = t_idx < valid_topk  # bounds for actual processing

        # Load indices for this tile: [BLOCK_T]
        raw_indices = tl.load(
            indices_ptr + bid * stride_ib + t_idx,
            mask=t_in_bounds,
            other=-1,
        )
        idx_valid = t_valid & (raw_indices >= 0)  # [BLOCK_T] mask

        # Page addressing: [BLOCK_T] (clamp for safe addressing of invalid tokens)
        safe_indices = tl.where(idx_valid, raw_indices, tl.zeros_like(raw_indices))
        page_ids = (safe_indices // page_size).to(tl.int64)
        page_offs_t = (safe_indices % page_size).to(tl.int64)
        token_data_bases = page_ids * page_bytes + page_offs_t * 576  # [BLOCK_T] int64

        # ---- Vectorized NOPE FP8 gather: [BLOCK_T, NOPE_PAD] ----
        nope_addrs = token_data_bases[:, None] + nope_offs[None, :].to(tl.int64)
        nope_2d_mask = idx_valid[:, None] & nope_mask[None, :]
        kv_nope_fp8 = tl.load(
            cache_fp8_ptr + nope_addrs,
            mask=nope_2d_mask,
            other=0.0,
        )

        # ---- Vectorized scale gather + dequant: [BLOCK_T, NOPE_PAD] ----
        scale_bases = page_ids * page_bytes + scale_section_off + page_offs_t * 8
        scale_addrs = scale_bases[:, None] + group_ids[None, :]
        scale_raw = tl.load(
            cache_uint8_ptr + scale_addrs,
            mask=nope_2d_mask,
            other=127,
        )
        scale_f32 = tl.math.exp2(scale_raw.to(tl.float32) - 127.0)
        kv_nope = tl.where(nope_2d_mask, kv_nope_fp8.to(tl.float32) * scale_f32, 0.0)

        # ---- Vectorized ROPE BF16 gather: [BLOCK_T, ROPE_DIM] ----
        rope_byte_bases = token_data_bases + 448
        rope_elem_bases = (rope_byte_bases // 2).to(tl.int64)
        rope_addrs = rope_elem_bases[:, None] + rope_offs[None, :].to(tl.int64)
        kv_rope = tl.load(
            cache_bf16_ptr + rope_addrs,
            mask=idx_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        # ---- Vectorized QK scores: [BLOCK_T] ----
        scores = tl.sum(q_nope[None, :] * kv_nope, axis=1) + tl.sum(
            q_rope[None, :] * kv_rope, axis=1
        )
        scores_log2 = tl.where(idx_valid, scores * LOG2E, -1e30)

        # ---- Online softmax update (base-2, tile-level) ----
        tile_max = tl.max(scores_log2)  # scalar
        m_new = tl.maximum(m_i, tile_max)

        alpha = tl.math.exp2(m_i - m_new)  # rescale factor
        p = tl.math.exp2(scores_log2 - m_new)  # [BLOCK_T] attention weights
        p = tl.where(idx_valid, p, 0.0)  # zero out invalid

        l_i = l_i * alpha + tl.sum(p)

        # ---- Vectorized V accumulation (K=V in MLA) ----
        acc_nope = acc_nope * alpha + tl.sum(p[:, None] * kv_nope, axis=0)
        acc_rope = acc_rope * alpha + tl.sum(p[:, None] * kv_rope, axis=0)
        m_i = m_new

    # ---- Normalize output ----
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc_nope = acc_nope / safe_l
    acc_rope = acc_rope / safe_l

    # LSE: convert from log2 back to natural log
    lse = tl.where(l_i > 0.0, m_i / LOG2E + tl.math.log(safe_l), float("-inf"))

    # ---- Store output ----
    o_base = bid * stride_ob + hid * stride_oh
    tl.store(O_ptr + o_base + nope_offs, acc_nope.to(tl.bfloat16), mask=nope_mask)
    tl.store(O_ptr + o_base + NOPE_DIM_RT + rope_offs, acc_rope.to(tl.bfloat16))
    tl.store(LSE_ptr + bid * H + hid, lse)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_T": 16}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_T": 32}, num_warps=8, num_stages=2),
    ],
    key=["topk_rounded"],
)
@triton.jit
def _tiled_sparse_v41_fp4_kernel(
    # Q: [T, H, 512] bf16
    Q_ptr,
    # Paged V41_FP4 KV cache — two typed views of same underlying memory
    cache_uint8_ptr,  # uint8 flat (1 byte/elem) — 256 packed E2M1 bytes per token
    cache_fp8_ptr,  # float8_e4m3fn flat (1 byte/elem) — 32 E4M3 scales per token
    # Indices: [T, topk] int32/int64
    indices_ptr,
    # Valid lengths: [T] int32/int64
    topk_len_ptr,
    # Output: [T, H, 512] bf16 and LSE: [T, H] float32 (natural log)
    O_ptr,
    LSE_ptr,
    # Scalars
    sm_scale: tl.float32,
    page_size: tl.int32,
    page_bytes: tl.int64,
    scale_section_off: tl.int64,  # page_size * 256
    H: tl.int32,
    topk: tl.int32,
    topk_rounded: tl.int32,  # for autotune key
    has_topk_len: tl.constexpr,
    # Strides
    stride_qb: tl.int64,
    stride_qh: tl.int64,
    stride_ob: tl.int64,
    stride_oh: tl.int64,
    stride_ib: tl.int64,
    # Constexprs
    DATA_BYTES: tl.constexpr,  # 256
    BLOCK_T: tl.constexpr,  # tokens per tile (16 or 32)
):
    """Tiled sparse MLA reader for V41_FP4 (288 B/tok) paged compressed KV cache.

    Grid: (T, H) — one block per (query_token, head) pair, supporting arbitrary
    T >= 1 (both decode T <= 64 and DSpark target_verify / extend T > 64).

    Accumulates QK dot-products and weighted V sums directly in even/odd 256-wide
    halves matching the low/high E2M1 nibbles, avoiding [BLOCK_T, 512] interleave
    in the inner loop and halving register pressure.
    """
    bid = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1).to(tl.int64)

    # ---- Load Q in even/odd halves matching low/high E2M1 nibbles ----
    q_base = bid * stride_qb + hid * stride_qh
    boffs = tl.arange(0, DATA_BYTES)  # [256]
    even_offs = 2 * boffs  # [0, 2, ..., 510]
    odd_offs = even_offs + 1  # [1, 3, ..., 511]

    q_even = tl.load(Q_ptr + q_base + even_offs).to(tl.float32) * sm_scale
    q_odd = tl.load(Q_ptr + q_base + odd_offs).to(tl.float32) * sm_scale

    # ---- Valid token count ----
    valid_topk = topk
    if has_topk_len:
        valid_topk = tl.load(topk_len_ptr + bid).to(tl.int32)
        valid_topk = tl.minimum(tl.maximum(valid_topk, 0), topk)

    # ---- Online softmax state (base-2 math) ----
    m_i: tl.float32 = -1e30
    l_i: tl.float32 = 0.0
    acc_even = tl.zeros([DATA_BYTES], dtype=tl.float32)
    acc_odd = tl.zeros([DATA_BYTES], dtype=tl.float32)

    # Byte j holds dims 2j (low nibble) and 2j+1 (high nibble), both sharing
    # 16-element E4M3 scale group (2j) // 16 == j // 8.
    scale_group_ids = (boffs // 8).to(tl.int64)  # [256], values in 0..31
    t_offs = tl.arange(0, BLOCK_T)

    # ---- Process tokens in tiles of BLOCK_T ----
    for tile_start in range(0, topk, BLOCK_T):
        t_idx = tile_start + t_offs
        t_in_bounds = t_idx < topk
        t_valid = t_idx < valid_topk

        raw_indices = tl.load(
            indices_ptr + bid * stride_ib + t_idx,
            mask=t_in_bounds,
            other=-1,
        )
        idx_valid = t_valid & (raw_indices >= 0)

        safe_indices = tl.where(idx_valid, raw_indices, tl.zeros_like(raw_indices))
        page_ids = (safe_indices // page_size).to(tl.int64)
        in_page = (safe_indices % page_size).to(tl.int64)
        page_byte_bases = page_ids * page_bytes
        token_data_bases = page_byte_bases + in_page * DATA_BYTES
        token_scale_bases = page_byte_bases + scale_section_off + in_page * 32

        # Gather 256 packed E2M1 bytes per token: [BLOCK_T, 256]
        data_addrs = token_data_bases[:, None] + boffs[None, :].to(tl.int64)
        packed = tl.load(
            cache_uint8_ptr + data_addrs,
            mask=idx_valid[:, None],
            other=0,
        )

        # Gather 32 E4M3 scales expanded across 256 byte positions: [BLOCK_T, 256]
        scale_addrs = token_scale_bases[:, None] + scale_group_ids[None, :]
        scale_f32 = tl.load(
            cache_fp8_ptr + scale_addrs,
            mask=idx_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        # Dequantize low (even dims) and high (odd dims) E2M1 nibbles
        kv_even = tl.where(
            idx_valid[:, None], _e2m1_code_to_fp32(packed & 0xF) * scale_f32, 0.0
        )
        kv_odd = tl.where(
            idx_valid[:, None],
            _e2m1_code_to_fp32((packed >> 4) & 0xF) * scale_f32,
            0.0,
        )

        # QK dot-product over even + odd halves: [BLOCK_T]
        scores = tl.sum(q_even[None, :] * kv_even, axis=1) + tl.sum(
            q_odd[None, :] * kv_odd, axis=1
        )
        scores_log2 = tl.where(idx_valid, scores * LOG2E, -1e30)

        # Online softmax update (base-2)
        tile_max = tl.max(scores_log2)
        m_new = tl.maximum(m_i, tile_max)

        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores_log2 - m_new)
        p = tl.where(idx_valid, p, 0.0)

        l_i = l_i * alpha + tl.sum(p)

        # V accumulation (K = V in MLA)
        acc_even = acc_even * alpha + tl.sum(p[:, None] * kv_even, axis=0)
        acc_odd = acc_odd * alpha + tl.sum(p[:, None] * kv_odd, axis=0)
        m_i = m_new

    # ---- Normalize output ----
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc_even = acc_even / safe_l
    acc_odd = acc_odd / safe_l

    # LSE: convert from log2 back to natural log (-inf for empty KV rows)
    lse = tl.where(l_i > 0.0, m_i / LOG2E + tl.math.log(safe_l), float("-inf"))

    # ---- Interleave once at final store for coalesced 512-dim BF16 write ----
    o_base = bid * stride_ob + hid * stride_oh
    cols = tl.arange(0, 2 * DATA_BYTES)
    out_bf16 = tl.interleave(acc_even.to(tl.bfloat16), acc_odd.to(tl.bfloat16))
    tl.store(O_ptr + o_base + cols, out_bf16)
    tl.store(LSE_ptr + bid * H + hid, lse)


def _normalize_triton_query_inputs(
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    int,
    int,
    int,
    int,
    bool,
]:
    """Normalize 4D [B, s_q, H, D] or 3D [T, H, D] inputs to flat T = B * s_q."""
    if q.ndim == 4:
        B, s_q, H, D = q.shape
        was_4d = True
    elif q.ndim == 3:
        B, H, D = q.shape
        s_q = 1
        was_4d = False
    else:
        raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

    T = B * s_q
    q_flat = q.squeeze(1) if (was_4d and s_q == 1) else q.reshape(T, H, D)
    if q_flat.stride(-1) != 1:
        q_flat = q_flat.contiguous()

    flat_indices = indices.reshape(T, -1)
    if not flat_indices.is_contiguous():
        flat_indices = flat_indices.contiguous()

    if topk_length is not None:
        if topk_length.numel() == T:
            topk_len_flat = topk_length.reshape(T)
        elif s_q > 1 and topk_length.numel() == B:
            topk_len_flat = topk_length.reshape(B, 1).expand(B, s_q).reshape(T)
        else:
            raise ValueError(
                f"topk_length shape {tuple(topk_length.shape)} incompatible with "
                f"(B={B}, s_q={s_q})"
            )
        if not topk_len_flat.is_contiguous():
            topk_len_flat = topk_len_flat.contiguous()
    else:
        topk_len_flat = None

    return q_flat, flat_indices, topk_len_flat, B, s_q, H, D, was_4d


def _flat_cache_uint8_view(k_cache: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    """Return a 1D uint8 view spanning all addressable page bytes of `k_cache`."""
    assert k_cache.element_size() == 1, f"Expected 1-byte cache dtype, got {k_cache.dtype}"
    num_pages = k_cache.shape[0]
    page_size = k_cache.shape[1]
    bpt = k_cache.shape[-1]
    page_bytes = k_cache.stride(0)
    total_elems = (num_pages - 1) * page_bytes + page_size * bpt if num_pages > 0 else 0
    raw_flat = k_cache.as_strided((total_elems,), (1,))
    return raw_flat.view(torch.uint8), page_size, int(page_bytes)


def _run_triton_sparse_decode(
    q: torch.Tensor,  # [B, s_q, H, D] or [T, H, D] bf16
    k_cache: torch.Tensor,  # [num_pages, page_size, 1, 584] float8/uint8
    indices: torch.Tensor,  # [B, ...] int32
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the tiled Triton sparse decode kernel on one V4 (584 B/tok) paged KV cache."""
    q_flat, flat_indices, topk_len_flat, B, s_q, H, D, was_4d = (
        _normalize_triton_query_inputs(q, indices, topk_length)
    )
    T = B * s_q
    topk = flat_indices.shape[1]

    out = torch.zeros(T, H, D, dtype=torch.bfloat16, device=q.device)
    lse = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)

    if T > 0 and topk > 0 and k_cache.shape[0] > 0:
        raw_uint8, page_size, page_bytes = _flat_cache_uint8_view(k_cache)
        raw_fp8 = raw_uint8.view(torch.float8_e4m3fn)
        raw_bf16 = raw_uint8.view(torch.bfloat16)

        topk_rounded = triton.next_power_of_2(topk)
        grid = (T, H)
        _tiled_sparse_decode_kernel[grid](
            q_flat,
            raw_fp8,
            raw_uint8,
            raw_bf16,
            flat_indices,
            (
                topk_len_flat
                if topk_len_flat is not None
                else torch.empty(0, device=q.device, dtype=torch.int32)
            ),
            out,
            lse,
            softmax_scale,
            page_size,
            page_bytes,
            int(page_size * _TOKEN_DATA_STRIDE),
            H,
            topk,
            topk_rounded,
            topk_len_flat is not None,
            q_flat.stride(0),
            q_flat.stride(1),
            out.stride(0),
            out.stride(1),
            flat_indices.stride(0),
            NOPE_PAD=512,
            ROPE_DIM=_ROPE_DIM,
            NOPE_DIM_RT=_NOPE_DIM,
        )

    if was_4d:
        return out.reshape(B, s_q, H, D), lse.reshape(B, s_q, H)
    return out, lse


def _run_triton_sparse_v41_fp4(
    q: torch.Tensor,  # [B, s_q, H, 512] or [T, H, 512] bf16
    k_cache: torch.Tensor,  # [num_pages, page_size, 1, 288] float8/uint8
    indices: torch.Tensor,  # [B, ...] int32
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the tiled Triton sparse MLA reader on one V41_FP4 (288 B/tok) paged KV cache.

    Returns `(out, lse)` where `lse` is in natural log (`-inf` for empty KV rows).
    For 4D `q` `[B, s_q, H, 512]`, returns `([B, s_q, H, 512], [B, s_q, H])`.
    """
    q_flat, flat_indices, topk_len_flat, B, s_q, H, D, was_4d = (
        _normalize_triton_query_inputs(q, indices, topk_length)
    )
    assert D >= _D, f"V41_FP4 sparse MLA expects query dim >= {_D}, got {D}"
    T = B * s_q
    topk = flat_indices.shape[1]

    if T > 0 and topk > 0 and k_cache.shape[0] > 0:
        out = torch.empty(T, H, _D, dtype=torch.bfloat16, device=q.device)
        lse = torch.empty((T, H), dtype=torch.float32, device=q.device)
        raw_uint8, page_size, page_bytes = _flat_cache_uint8_view(k_cache)
        raw_fp8 = raw_uint8.view(torch.float8_e4m3fn)

        topk_rounded = triton.next_power_of_2(topk)
        grid = (T, H)
        _tiled_sparse_v41_fp4_kernel[grid](
            q_flat,
            raw_uint8,
            raw_fp8,
            flat_indices,
            (
                topk_len_flat
                if topk_len_flat is not None
                else torch.empty(0, device=q.device, dtype=torch.int32)
            ),
            out,
            lse,
            softmax_scale,
            page_size,
            page_bytes,
            int(page_size * _V41_FP4_DATA_BYTES),
            H,
            topk,
            topk_rounded,
            topk_len_flat is not None,
            q_flat.stride(0),
            q_flat.stride(1),
            out.stride(0),
            out.stride(1),
            flat_indices.stride(0),
            DATA_BYTES=_V41_FP4_DATA_BYTES,
        )
    else:
        out = torch.zeros(T, H, _D, dtype=torch.bfloat16, device=q.device)
        lse = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)

    if was_4d:
        return out.reshape(B, s_q, H, _D), lse.reshape(B, s_q, H)
    return out, lse


def _merge_partial_attn(
    out1: torch.Tensor,
    lse1: torch.Tensor,
    out2: torch.Tensor,
    lse2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge two attention outputs using natural-log LSE-weighted combination.

    Safe against `-inf` on either or both branches: if both `lse1` and `lse2`
    are `-inf` (0 valid KV tokens in both caches), returns `(0.0, -inf)` with
    no `NaN`.

    out: [..., H, D] bf16,  lse: [..., H] float32 (natural log)
    """
    valid1 = lse1 > -1e20
    valid2 = lse2 > -1e20
    has_any = valid1 | valid2
    max_lse = torch.maximum(lse1, lse2)
    safe_max = torch.where(has_any, max_lse, torch.zeros_like(max_lse))

    safe_lse1 = torch.where(valid1, lse1, safe_max)
    safe_lse2 = torch.where(valid2, lse2, safe_max)
    w1 = torch.where(valid1, torch.exp(safe_lse1 - safe_max), torch.zeros_like(lse1))
    w2 = torch.where(valid2, torch.exp(safe_lse2 - safe_max), torch.zeros_like(lse2))
    total = w1 + w2
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))

    safe_out1 = torch.where(
        valid1.unsqueeze(-1),
        out1.float(),
        torch.zeros_like(out1, dtype=torch.float32),
    )
    safe_out2 = torch.where(
        valid2.unsqueeze(-1),
        out2.float(),
        torch.zeros_like(out2, dtype=torch.float32),
    )
    merged = (
        w1.unsqueeze(-1) * safe_out1 + w2.unsqueeze(-1) * safe_out2
    ) / safe_total.unsqueeze(-1)
    merged_lse = torch.where(
        has_any,
        safe_max + torch.log(safe_total),
        torch.full_like(max_lse, float("-inf")),
    )
    return merged.to(torch.bfloat16), merged_lse


def _apply_attn_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply attention sink normalization once in natural-log space.

    The sink adds to the softmax denominator without contributing output,
    effectively down-weighting all attention scores. If `lse == -inf` (empty KV
    row), output stays exact `0.0` and `combined_lse == attn_sink` (no `NaN`
    even when `attn_sink == -inf`).

    out: [..., H, D] bf16,  lse: [..., H] f32,  attn_sink: [H] f32
    """
    sink_shape = (1,) * (lse.ndim - 1) + (-1,)
    sink_lse = attn_sink.float().view(sink_shape).expand_as(lse)
    combined_lse = torch.logaddexp(lse, sink_lse)
    valid = lse > -1e20
    safe_lse = torch.where(valid, lse, torch.zeros_like(lse))
    safe_combined = torch.where(valid, combined_lse, torch.zeros_like(combined_lse))
    w = torch.where(valid, torch.exp(safe_lse - safe_combined), torch.zeros_like(lse))
    safe_out = torch.where(
        valid.unsqueeze(-1),
        out.float(),
        torch.zeros_like(out, dtype=torch.float32),
    )
    scaled_out = safe_out * w.unsqueeze(-1)
    return scaled_out.to(torch.bfloat16), combined_lse


def _run_triton_single_cache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if k_cache.shape[-1] == _V41_FP4_BPT:
        return _run_triton_sparse_v41_fp4(
            q, k_cache, indices, topk_length, softmax_scale
        )
    return _run_triton_sparse_decode(
        q, k_cache, indices, topk_length, softmax_scale
    )


def flash_mla_sparse_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    head_dim_v: int,
    softmax_scale: float,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SM120-optimized sparse MLA decode/verify using tiled Triton kernels.

    Processes main (SWA `V4`) and extra (`V4` c4/c128 or `V41_FP4` c1/c2)
    caches separately, merges via natural-log LSE combination, and applies
    `attn_sink` once.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    out, lse = _run_triton_single_cache(
        q,
        k_cache,
        indices,
        topk_length,
        softmax_scale,
    )

    if extra_k_cache is not None and extra_indices is not None:
        out_extra, lse_extra = _run_triton_single_cache(
            q,
            extra_k_cache,
            extra_indices,
            extra_topk_length,
            softmax_scale,
        )
        out, lse = _merge_partial_attn(out, lse, out_extra, lse_extra)

    if head_dim_v < out.shape[-1]:
        out = out[..., :head_dim_v]

    if attn_sink is not None:
        out, lse = _apply_attn_sink(out, lse, attn_sink)

    return out, (lse.permute(0, 2, 1) if lse.ndim == 3 else lse)
