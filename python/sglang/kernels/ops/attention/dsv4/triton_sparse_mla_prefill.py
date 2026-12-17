# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Fused Triton sparse-MLA prefill for DeepSeek-V4.1 (D_QK=512, D_V=512, attn_sink, topk_length) on CUDA.
"""

import torch
import triton
import triton.language as tl

_FIT_TILE = {}

@triton.jit
def _sparse_mla_prefill_dsv4_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    sink_ptr,
    o_ptr,
    sm_scale,
    topk,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IDX64: tl.constexpr,
):
    t = tl.program_id(0)
    t64 = t.to(tl.int64)

    h = tl.arange(0, BLOCK_H)
    hmask = h < H
    D_SPLIT: tl.constexpr = 256
    d1 = tl.arange(0, D_SPLIT)
    d2 = tl.arange(0, D_SPLIT) + D_SPLIT

    qb = q_ptr + t64 * stride_qt
    q_main = tl.load(qb + h[:, None] * stride_qh + d1[None, :], mask=hmask[:, None], other=0.0)
    q_tail = tl.load(qb + h[:, None] * stride_qh + d2[None, :], mask=hmask[:, None], other=0.0)

    # Load attn_sink: [H]
    if HAS_SINK:
        sink = tl.load(sink_ptr + h, mask=hmask, other=0.0).to(tl.float32)
        m_i = sink
        l_i = tl.full([BLOCK_H], 1.0, tl.float32)
    else:
        m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
        l_i = tl.zeros([BLOCK_H], tl.float32)
    
    acc_1 = tl.zeros([BLOCK_H, D_SPLIT], tl.float32)
    acc_2 = tl.zeros([BLOCK_H, D_SPLIT], tl.float32)

    n = tl.arange(0, BLOCK_N)
    k_len = tl.load(len_ptr + t)
    for k0 in tl.range(0, k_len, BLOCK_N):
        idx = tl.load(idx_ptr + t64 * topk + k0 + n, mask=(k0 + n) < k_len, other=-1)
        valid = idx >= 0
        if IDX64:
            row = tl.where(valid, idx, 0).to(tl.int64)
        else:
            row = tl.where(valid, idx, 0)
        
        kb = kv_ptr + row[:, None] * D_QK
        kv_main = tl.load(kb + d1[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(kb + d2[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(q_main.to(kv_main.dtype), tl.trans(kv_main))
        qk = tl.dot(q_tail.to(kv_tail.dtype), tl.trans(kv_tail), qk) * sm_scale
        qk = tl.where(valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        
        p_cast = p.to(kv_main.dtype)
        acc_1 = acc_1 * alpha[:, None] + tl.dot(p_cast, kv_main)
        acc_2 = acc_2 * alpha[:, None] + tl.dot(p_cast, kv_tail)
        m_i = m_new

    # Incorporate attn_sink: handled by max tracking and initialization
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)

    acc_1 = acc_1 * (1.0 / l_safe[:, None])
    acc_2 = acc_2 * (1.0 / l_safe[:, None])
    
    ob = o_ptr + t64 * stride_ot + h[:, None] * stride_oh
    tl.store(ob + d1[None, :], acc_1.to(o_ptr.dtype.element_ty), mask=hmask[:, None])
    tl.store(ob + d2[None, :], acc_2.to(o_ptr.dtype.element_ty), mask=hmask[:, None])


def _smem_fallbacks(bn, stages):
    seen, out = set(), []
    for cand in (
        (bn, stages),
        (bn, 2),
        (bn // 2, stages),
        (bn // 2, 2),
        (bn // 4, 2),
        (16, 2),
    ):
        b, ns = max(16, cand[0]), max(1, cand[1])
        if (b, ns) not in seen:
            seen.add((b, ns))
            out.append((b, ns))
    return out


def _tile_candidates(h, device, bn, stages):
    cands = _smem_fallbacks(bn, stages)
    fit = _FIT_TILE.get((h, device.index))
    if fit in cands:
        cands.remove(fit)
        cands.insert(0, fit)
    return cands


def sparse_mla_prefill_dsv4(
    q,
    kv,
    indices,
    sm_scale,
    attn_sink,
    topk_length,
    out=None,
    int64_indexing=None,
    real_heads=None,
):
    if kv.dim() == 3:
        assert kv.shape[1] == 1
        kv = kv.squeeze(1)
    if indices.dim() == 3:
        assert indices.shape[1] == 1
        indices = indices.squeeze(1)
        
    T, orig_h, d_qk = q.shape
    d_v = d_qk
    assert d_qk == 512, "Kernel expects D_QK=512 for DSV4.1"

    h = orig_h if real_heads is None else int(real_heads)
    assert 1 <= h <= orig_h, f"real_heads={h} out of range for orig_h={orig_h}"

    if q.stride(-1) != 1:
        q = q.contiguous()

    topk = indices.shape[-1]
    kv, indices = kv.contiguous(), indices.contiguous()
    if kv.dtype != torch.bfloat16:
        raise TypeError("sparse_mla_prefill_dsv4 needs a bf16 KV cache")

    if out is None:
        out = torch.zeros(T, orig_h, d_v, dtype=torch.bfloat16, device=q.device)
    else:
        assert out.shape == (T, orig_h, d_v), f"Expected out shape {(T, orig_h, d_v)}, got {tuple(out.shape)}"
        assert out.stride(-1) == 1, "out must have contiguous last dimension"

    if T == 0:
        return out

    if topk_length.stride(0) != 1:
        topk_length = topk_length.contiguous()

    if attn_sink is not None:
        assert attn_sink.shape[0] >= h, f"attn_sink len {attn_sink.shape[0]} < h={h}"
        if attn_sink.stride(0) != 1:
            attn_sink = attn_sink.contiguous()
    sink_ptr = attn_sink if attn_sink is not None else q

    if int64_indexing is None:
        idx64 = kv.shape[0] > (2**31 - 1 - (d_qk - 1)) // d_qk
    else:
        idx64 = bool(int64_indexing)

    # SM120 tuned config: (64, 4, 2)
    bn, warps, stages = (64, 4, 2)
    block_h = max(16, triton.next_power_of_2(h))

    for bn_try, ns_try in _tile_candidates(h, q.device, bn, stages):
        try:
            _sparse_mla_prefill_dsv4_kernel[(T,)](
                q,
                kv,
                indices,
                topk_length,
                sink_ptr,
                out,
                sm_scale,
                topk,
                q.stride(0),
                q.stride(1),
                out.stride(0),
                out.stride(1),
                H=h,
                BLOCK_H=block_h,
                D_QK=d_qk,
                D_V=d_v,
                BLOCK_N=bn_try,
                num_warps=warps,
                num_stages=ns_try,
                HAS_SINK=(attn_sink is not None),
                IDX64=idx64,
            )
        except triton.runtime.errors.OutOfResources:
            continue
        _FIT_TILE[(h, q.device.index)] = (bn_try, ns_try)
        return out

    raise triton.runtime.errors.OutOfResources(
        0, 0, "shared memory: no fallback config fits this device/shape"
    )
