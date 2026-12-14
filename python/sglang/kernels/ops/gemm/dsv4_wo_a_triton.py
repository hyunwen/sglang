"""Triton grouped einsum and FP8 [32, 32] weight support for DeepSeek-V4.1 ``wo_a``.

Under TP8 (``wo_a.shape == (1, 1024, 4096)``), SGLang's TP4 Blackwell BF16 fast
paths (``(2, 1024, 4096)``) do not match and ``wo_a_fp8_gemm_enabled`` only accepts
128x128 blocks, forcing a BF16 load-time dequantization and cuBLAS fallback.
Ported from XTier's ``wo_a`` kernel:
- Retains checkpoint FP8 ``wo_a`` with [32, 32] E8M0 block scales when exact
  roundtrip verification passes (saving ~1.25 GiB across 40 target layers).
- Runs a Triton grouped einsum with FP32 accumulation for decode/verify
  batches (``T <= SGLANG_DSV41_WO_A_TRITON_MAX_T``, default 96) and dequantized
  token-major BF16 GEMM for larger prefill chunks.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

_FAST_TP4_SHAPE = (2, 1024, 4096)
_BLOCK_T = 16
_BLOCK_R = 32
_BLOCK_H = 128

_DEQUANT_SCRATCH: dict[tuple[torch.device, int], torch.Tensor] = {}


def _has_hw_fp8() -> bool:
    return (
        torch.cuda.is_available()
        and tuple(torch.cuda.get_device_capability()) >= (8, 9)
    )


_HW_FP8 = tl.constexpr(_has_hw_fp8())


@triton.jit
def _e4m3_f32(b):
    """Decode FP8 E4M3fn byte -> FP32 (hardware cvt on SM89+, exact software else)."""
    if _HW_FP8:
        return b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    v = b.to(tl.int32)
    bits = (((v & 0x7F) + 0x3C0) << 20) | ((v & 0x80) << 24)
    sub = (v & 7).to(tl.float32) * 0.001953125
    sub = tl.where((v & 0x80) != 0, -sub, sub)
    mag = tl.where((v & 0x78) == 0, sub, bits.to(tl.float32, bitcast=True))
    return tl.where((v & 0x7F) == 0x7F, float("nan"), mag)


@triton.jit
def _wo_a_einsum_kernel(
    o_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    T,
    o_st,
    o_sg,
    o_sh,
    w_sg,
    w_sr,
    w_sh,
    s_stride,
    out_st,
    out_sg,
    out_sr,
    R: tl.constexpr,
    D: tl.constexpr,
    FP8: tl.constexpr,
    SCALE_BN: tl.constexpr,
    SCALE_BK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute out[t, g, r] = sum_h o[t, g, h] * w[g, r, h] with FP32 accumulation."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    r = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    g = tl.program_id(2)
    t_mask, r_mask = t < T, r < R
    acc = tl.zeros((BLOCK_T, BLOCK_R), tl.float32)
    for h0 in range(0, D, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        h_mask = h < D
        a = tl.load(
            o_ptr + t[:, None] * o_st + g * o_sg + h[None, :] * o_sh,
            mask=t_mask[:, None] & h_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + g * w_sg + r[:, None] * w_sr + h[None, :] * w_sh,
            mask=r_mask[:, None] & h_mask[None, :],
            other=0.0,
        )
        if FP8:
            k = h0 // SCALE_BK + tl.arange(0, BLOCK_H // SCALE_BK)
            s = tl.load(
                s_ptr + ((g * R + r) // SCALE_BN)[:, None] * s_stride + k[None, :],
                mask=r_mask[:, None] & (k * SCALE_BK < D)[None, :],
                other=0.0,
            )
            w = tl.reshape(
                tl.reshape(
                    _e4m3_f32(w), (BLOCK_R, BLOCK_H // SCALE_BK, SCALE_BK)
                )
                * s[:, :, None],
                (BLOCK_R, BLOCK_H),
            ).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc=acc)
    tl.store(
        out_ptr + t[:, None] * out_st + g * out_sg + r[None, :] * out_sr,
        acc.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & r_mask[None, :],
    )


@triton.jit
def _wo_a_dequant_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    rows,
    cols,
    s_stride,
    SCALE_BN: tl.constexpr,
    SCALE_BK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (r < rows)[:, None] & (c < cols)[None, :]
    w = tl.load(w_ptr + r[:, None] * cols + c[None, :], mask=mask, other=0.0)
    s = tl.load(
        s_ptr + (r // SCALE_BN)[:, None] * s_stride + (c // SCALE_BK)[None, :],
        mask=mask,
        other=0.0,
    )
    tl.store(
        out_ptr + r[:, None] * cols + c[None, :],
        (_e4m3_f32(w) * s).to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _wo_a_prefill_bf16_kernel(
    o_ptr,
    w_ptr,
    out_ptr,
    T,
    o_st,
    o_sg,
    w_sg,
    w_sr,
    out_st,
    out_sg,
    R: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Token-major grouped BF16 GEMM without [G, T, D] transpose copies."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    num_t = tl.cdiv(T, BT)
    num_r = R // BR
    group_size = GROUP_M * num_r
    first_t = (pid // group_size) * GROUP_M
    gm = tl.minimum(num_t - first_t, GROUP_M)
    tid = first_t + (pid % gm)
    rid = (pid % group_size) // gm
    t = tid * BT + tl.arange(0, BT)
    r = rid * BR + tl.arange(0, BR)
    tm = t < T
    acc = tl.zeros((BT, BR), dtype=tl.float32)
    o_base = o_ptr + t[:, None] * o_st + g * o_sg
    w_base = w_ptr + g * w_sg + r[:, None] * w_sr
    for h0 in range(0, D, BH):
        h = h0 + tl.arange(0, BH)
        a = tl.load(o_base + h[None, :], mask=tm[:, None], other=0.0)
        wb = tl.load(w_base + h[None, :])
        acc = tl.dot(a, tl.trans(wb), acc=acc)
    tl.store(
        out_ptr + t[:, None] * out_st + g * out_sg + r[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=tm[:, None],
    )


def wo_a_triton_einsum(
    o: torch.Tensor, wo_a: torch.Tensor, scale: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """o [T, G, D] BF16 x wo_a [G, R, D] (FP8 + scale or BF16) -> [T, G, R] BF16."""
    T, G, D = o.shape
    R = wo_a.shape[1]
    out = torch.empty((T, G, R), dtype=o.dtype, device=o.device)
    fp8 = scale is not None
    s = scale if fp8 else wo_a
    grid = (triton.cdiv(T, _BLOCK_T), triton.cdiv(R, _BLOCK_R), G)
    _wo_a_einsum_kernel[grid](
        o,
        wo_a.view(torch.uint8) if fp8 else wo_a,
        s,
        out,
        T,
        *o.stride(),
        *wo_a.stride(),
        s.stride(0),
        *out.stride(),
        R=R,
        D=D,
        FP8=fp8,
        SCALE_BN=G * R // scale.shape[0] if fp8 else 1,
        SCALE_BK=D // scale.shape[1] if fp8 else 1,
        BLOCK_T=_BLOCK_T,
        BLOCK_R=_BLOCK_R,
        BLOCK_H=_BLOCK_H,
        num_warps=4,
        num_stages=3,
    )
    return out


def dequantize_wo_a_fp8(
    w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Dequantize FP8 [rows, cols] + block scale -> BF16 out [rows, cols]."""
    rows, cols = w.shape
    _wo_a_dequant_kernel[(triton.cdiv(rows, 64), triton.cdiv(cols, 128))](
        w.view(torch.uint8),
        scale,
        out,
        rows,
        cols,
        scale.stride(0),
        SCALE_BN=rows // scale.shape[0],
        SCALE_BK=cols // scale.shape[1],
        BLOCK_M=64,
        BLOCK_N=128,
        num_warps=4,
    )
    return out


def wo_a_triton_prefill_bf16(o: torch.Tensor, wo_a: torch.Tensor) -> torch.Tensor:
    """Large-T token-major grouped BF16 GEMM avoiding transpose copies."""
    T, G, D = o.shape
    R = wo_a.shape[1]
    br = 256 if R % 256 == 0 else 128
    out = torch.empty((T, G, R), dtype=o.dtype, device=o.device)
    _wo_a_prefill_bf16_kernel[(triton.cdiv(T, 128) * (R // br), G)](
        o,
        wo_a,
        out,
        T,
        o.stride(0),
        o.stride(1),
        wo_a.stride(0),
        wo_a.stride(1),
        out.stride(0),
        out.stride(1),
        R=R,
        D=D,
        BT=128,
        BR=br,
        BH=64,
        GROUP_M=4 if br == 256 else 8,
        num_warps=8,
        num_stages=3,
    )
    return out


def try_wo_a_triton_matmul(
    o: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run Triton FP8 or BF16 grouped wo_a GEMM when eligible; else return None."""
    if not envs.SGLANG_DSV41_WO_A_TRITON.get():
        return None
    if not (o.dim() == 3 and o.dtype == torch.bfloat16 and o.is_cuda):
        return None

    has_fp8_scale = wo_a_scale is not None and wo_a.dtype == torch.float8_e4m3fn
    max_t = envs.SGLANG_DSV41_WO_A_TRITON_MAX_T.get()
    is_tp4_fast = tuple(wo_a.shape) == _FAST_TP4_SHAPE

    if 0 < o.shape[0] <= max_t and (
        has_fp8_scale or (wo_a.dtype == torch.bfloat16 and not is_tp4_fast)
    ):
        return wo_a_triton_einsum(o, wo_a, wo_a_scale if has_fp8_scale else None)

    w_bf16 = wo_a
    if has_fp8_scale:
        key = (wo_a.device, wo_a.numel())
        scratch = _DEQUANT_SCRATCH.get(key)
        if scratch is None:
            scratch = torch.empty(wo_a.shape, dtype=torch.bfloat16, device=wo_a.device)
            _DEQUANT_SCRATCH[key] = scratch
        flat = wo_a.reshape(-1, wo_a.shape[-1])
        w_bf16 = dequantize_wo_a_fp8(
            flat, wo_a_scale, scratch.view(flat.shape)
        ).view(wo_a.shape)

    if (
        o.shape[0] > max_t
        and w_bf16.dtype == torch.bfloat16
        and tuple(w_bf16.shape) != _FAST_TP4_SHAPE
        and o.stride(2) == 1
        and w_bf16.is_contiguous()
        and w_bf16.shape[1] % 128 == 0
        and w_bf16.shape[2] % 64 == 0
        and torch.cuda.get_device_capability(o.device)[0] >= 8
    ):
        return wo_a_triton_prefill_bf16(o, w_bf16)

    if has_fp8_scale:
        return torch.einsum("tgd,grd->tgr", o, w_bf16)
    return None
