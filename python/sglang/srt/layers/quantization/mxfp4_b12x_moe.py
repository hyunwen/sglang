"""DeepSeek-V4/V4.1 MXFP4 expert backend backed by b12x W4A8 MoE (SM120/SM121).

Strictly opt-in via ``--moe-runner-backend b12x``. Pads TP-sharded intermediate
sizes to a multiple of 64 (e.g. DeepSeek-V4.1 TP8 ``288 -> 320``), preserving
``n % 128 == 64`` so ``b12x`` uses its in-place ``n64_repack`` W4A8 path instead
of padding all the way to 384.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.srt.layers.moe.moe_runner.b12x import (
    B12xMxfp4MoeQuantInfo,
    _import_b12x_fused_moe_api,
    is_b12x_available,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

# MXFP4 group/block size (E8M0 scale per 32 fp4 weights).
_GROUP_SIZE = 32
# b12x W4A8_MX requires hidden_size divisible by 256 (execution.py:917).
_HIDDEN_ALIGNMENT = 256
# b12x W4A8 MXFP4 supports 64-element intermediate alignment (n % 128 == 64
# triggers in-place n64_repack, e.g. TP8 288 -> 320 vs Humming/CUTLASS 384).
_ALIGNMENT = 64
# Neutral E8M0 exponent byte representing scale 1.0 (2^(127 - 127)).
_UE8M0_ONE = 127


def _pad_intermediate_size_to_64(layer: Module, moe_runner_config=None) -> bool:
    """Zero-pad unaligned TP-sharded MXFP4 intermediate dims (e.g. 288 -> 320).

    Uses zero FP4 weights and unit (1.0, raw byte 127) E8M0 scales on ``[up; gate]``
    and down projections so ``SwiGLU(0) * 0 == 0`` and padded channels contribute
    zero bit-identically.
    """
    intermediate_size = layer.w13_weight.shape[1] // 2
    padded_size = (intermediate_size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
    if padded_size == intermediate_size:
        return False

    E = layer.w13_weight.shape[0]
    was_cuda = layer.w13_weight.is_cuda

    for name, fill_byte in (("w13_weight", 0), ("w13_weight_scale_inv", _UE8M0_ONE)):
        param = getattr(layer, name)
        raw = param.data.view(torch.uint8)
        padded_u8 = torch.full(
            (E, 2 * padded_size, raw.shape[2]),
            fill_byte,
            dtype=torch.uint8,
            device=raw.device,
        )
        padded_u8[:, :intermediate_size] = raw[:, :intermediate_size]
        padded_u8[:, padded_size : padded_size + intermediate_size] = raw[
            :, intermediate_size:
        ]
        setattr(
            layer,
            name,
            Parameter(padded_u8.view(param.dtype), requires_grad=False),
        )

    for name, divisor, fill_byte in (
        ("w2_weight", 2, 0),
        ("w2_weight_scale_inv", _GROUP_SIZE, _UE8M0_ONE),
    ):
        param = getattr(layer, name)
        raw = param.data.view(torch.uint8)
        padded_u8 = torch.full(
            (E, raw.shape[1], padded_size // divisor),
            fill_byte,
            dtype=torch.uint8,
            device=raw.device,
        )
        padded_u8[:, :, : raw.shape[2]] = raw
        setattr(
            layer,
            name,
            Parameter(padded_u8.view(param.dtype), requires_grad=False),
        )

    layer.intermediate_size_per_partition = padded_size
    if moe_runner_config is not None:
        moe_runner_config.intermediate_size_per_partition = padded_size

    if was_cuda:
        torch.cuda.empty_cache()

    log_info_on_rank0(
        logger,
        f"Padded DSv4 MXFP4 intermediate_size_per_partition from {intermediate_size} "
        f"to {padded_size} for {_ALIGNMENT}-element b12x W4A8 alignment.",
    )
    return True


class Mxfp4B12xMoEMethod:
    """b12x MXFP4 W4A8 MoE backend for SM120/SM121 (consumer Blackwell)."""

    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, fp8_method, prefix: str):
        if not is_b12x_available():
            raise RuntimeError(
                "Mxfp4B12xMoEMethod requires either standalone 'b12x' "
                "('b12x.moe.fused_moe.api') or FlashInfer with vendored "
                "'flashinfer.experimental.b12x' installed."
            )
        self._fp8 = fp8_method
        self.prefix = prefix
        self._swiglu_limit: Optional[float] = None
        self._params_dtype: torch.dtype = torch.bfloat16
        self.moe_runner_config = None
        self.runner = None

    @property
    def load_up_proj_weight_first(self) -> bool:
        """Load W13 directly as ``[up; gate]`` matching b12x ``w13_layout='w13'``."""
        return True

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype,
        **extra_weight_attrs,
    ):
        if hidden_size % _HIDDEN_ALIGNMENT != 0:
            raise ValueError(
                "Mxfp4B12xMoEMethod requires hidden_size to be a multiple of "
                f"{_HIDDEN_ALIGNMENT} for b12x w4a8_mx (got hidden={hidden_size})."
            )
        if intermediate_size_per_partition % _GROUP_SIZE != 0:
            raise ValueError(
                "Mxfp4B12xMoEMethod requires intermediate_size_per_partition to "
                f"be a multiple of {_GROUP_SIZE} "
                f"(got intermediate={intermediate_size_per_partition})."
            )
        self._params_dtype = (
            params_dtype if params_dtype is not None else torch.bfloat16
        )
        # Keep checkpoint scales in native E8M0 instead of staging them as FP32.
        self._fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            fp4_scale_dtype=torch.float8_e8m0fnu,
            **extra_weight_attrs,
        )

    def create_moe_runner(self, layer: Module, moe_runner_config) -> None:
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        if not is_b12x_available():
            raise RuntimeError(
                "Mxfp4B12xMoEMethod requires 'b12x' to be installed."
            )

        if layer.w13_weight.is_cuda and not get_platform().is_sm120:
            raise RuntimeError(
                "Mxfp4B12xMoEMethod (--moe-runner-backend b12x) requires a "
                "consumer Blackwell GPU (SM120/SM121)."
            )

        activation = getattr(moe_runner_config, "activation", "silu")
        is_gated = getattr(moe_runner_config, "is_gated", True)
        if activation != "silu" or not is_gated:
            raise ValueError(
                "Mxfp4B12xMoEMethod only supports gated SiLU (SwiGLU), got "
                f"activation={activation!r}, is_gated={is_gated!r}."
            )

        if getattr(moe_runner_config, "gemm1_clamp_limit", None) is not None:
            raise ValueError(
                "Mxfp4B12xMoEMethod does not support post-SiLU gemm1_clamp_limit "
                "(b12x only implements pre-SiLU swiglu_limit)."
            )
        if getattr(moe_runner_config, "gemm1_alpha", None) is not None:
            raise ValueError(
                "Mxfp4B12xMoEMethod does not support custom gemm1_alpha."
            )
        if getattr(moe_runner_config, "gemm1_beta", None) is not None:
            raise ValueError(
                "Mxfp4B12xMoEMethod does not support custom gemm1_beta."
            )
        if getattr(moe_runner_config, "apply_router_weight_on_input", False):
            raise ValueError(
                "Mxfp4B12xMoEMethod does not support apply_router_weight_on_input "
                "for b12x w4a8_mx."
            )

        swiglu_limit = getattr(moe_runner_config, "swiglu_limit", None)
        self._swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else None

        self.moe_runner_config = moe_runner_config
        if getattr(moe_runner_config, "layer", None) is None:
            moe_runner_config.layer = layer

        self.runner = MoeRunner(MoeRunnerBackend.B12X, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self.runner.runner_backend

    def get_moe_routing_method_type(
        self, layer: Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        return requested_method

    def process_weights_after_loading(self, layer: Module) -> None:
        self._fp8.process_weights_after_loading(layer)

        if getattr(layer, "_mega_moe_weights_built", False):
            return

        log_info_on_rank0(
            logger,
            f"Preparing DSv4 MXFP4 experts for b12x W4A8_MX (layer: {self.prefix})...",
        )

        for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
            scale = getattr(layer, name)
            if scale.dtype != torch.float8_e8m0fnu:
                raise TypeError(
                    f"{name} must remain native E8M0 for b12x MXFP4, "
                    f"got {scale.dtype}."
                )

        did_pad = _pad_intermediate_size_to_64(
            layer, getattr(self, "moe_runner_config", None)
        )

        E = int(layer.w13_weight.shape[0])
        padded_N = int(layer.w13_weight.shape[1]) // 2
        K = int(layer.w13_weight.shape[2]) * 2
        dev = layer.w13_weight.device
        params_dtype = (
            getattr(self, "_params_dtype", None)
            or getattr(layer, "params_dtype", None)
            or torch.bfloat16
        )

        w13_u8 = layer.w13_weight.data.view(torch.uint8).contiguous()
        w2_u8 = layer.w2_weight.data.view(torch.uint8).contiguous()
        w13_s_u8 = layer.w13_weight_scale_inv.data.view(torch.uint8).contiguous()
        w2_s_u8 = layer.w2_weight_scale_inv.data.view(torch.uint8).contiguous()
        ones = torch.ones((E,), dtype=torch.float32, device=dev)

        api = _import_b12x_fused_moe_api()
        weight_plan = api.plan_weights(
            quant_modes="w4a8_mx",
            source_format="fp4_e8m0_k32",
            activation="silu",
            params_dtype=params_dtype,
            num_experts=E,
            hidden_size=K,
            intermediate_size=padded_N,
            w13_layout="w13",
        )
        prepared = api.prepare_weights(
            plan=weight_plan,
            params_dtype=params_dtype,
            w1_fp4=w13_u8,
            w1_blockscale=w13_s_u8,
            w1_global_scale=ones,
            a1_gscale=ones,
            w2_fp4=w2_u8,
            w2_blockscale=w2_s_u8,
            w2_global_scale=ones,
            a2_gscale=ones,
        )

        layer._b12x_prepared_experts = prepared
        layer._b12x_weight_plan = weight_plan
        layer._b12x_swiglu_limit = self._swiglu_limit
        layer._b12x_params_dtype = params_dtype
        layer._dsv4_mxfp4_backend = "b12x"

        # Drop raw parameter attributes after b12x prepares its own tensor views:
        # in-place aliased storage stays alive via _b12x_prepared_experts while
        # any un-aliased pre-repack buffers can be reclaimed immediately.
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            if hasattr(layer, name):
                delattr(layer, name)

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def apply(
        self,
        layer: Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        quant_info = B12xMxfp4MoeQuantInfo(
            prepared_experts=layer._b12x_prepared_experts,
            weight_plan=layer._b12x_weight_plan,
            swiglu_limit=getattr(layer, "_b12x_swiglu_limit", self._swiglu_limit),
            params_dtype=getattr(layer, "_b12x_params_dtype", self._params_dtype),
        )
        return self.runner.run(dispatch_output, quant_info)
