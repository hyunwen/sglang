"""b12x W4A8 MXFP4 fused MoE runner (SM120/SM121)."""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.runtime_context import get_resources

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

_REQUIRED_B12X_API_ATTRS = (
    "plan_weights",
    "prepare_weights",
    "Caps",
    "plan",
    "run",
)

# Module-level cache:
# (weight_plan_key, num_topk, device_str, swiglu_limit, bucket_tokens)
#   -> (TPMoEScratchPlan, compact_launches | None)
_B12X_SCRATCH_PLAN_CACHE: dict[
    tuple[Any, int, str, Optional[float], int], tuple[Any, Any]
] = {}


def _import_b12x_fused_moe_api():
    """Import b12x's fused MoE API from standalone ``b12x`` or vendored
    ``flashinfer.experimental.b12x``.
    """
    first_err: Exception | None = None
    try:
        return importlib.import_module("b12x.moe.fused_moe.api")
    except ImportError as exc:
        first_err = exc

    compat_mod = None
    installed_alias = False
    try:
        compat_mod = importlib.import_module(
            "flashinfer.experimental.b12x._compat.b12x"
        )
    except ImportError:
        compat_mod = None

    if compat_mod is not None and "b12x" not in sys.modules:
        sys.modules["b12x"] = compat_mod
        installed_alias = True

    try:
        return importlib.import_module("b12x.moe.fused_moe.api")
    except ImportError:
        pass

    try:
        return importlib.import_module(
            "flashinfer.experimental.b12x.moe.fused_moe.api"
        )
    except ImportError as exc:
        if installed_alias and sys.modules.get("b12x") is compat_mod:
            sys.modules.pop("b12x", None)
        raise RuntimeError(
            "b12x MoE runner backend requires either the standalone 'b12x' "
            "package ('b12x.moe.fused_moe.api') or FlashInfer with vendored "
            "'flashinfer.experimental.b12x' installed."
        ) from (exc or first_err)


def is_b12x_available() -> bool:
    """Return True if the b12x fused MoE API can be imported."""
    try:
        api = _import_b12x_fused_moe_api()
    except (ImportError, RuntimeError):
        return False
    return all(hasattr(api, attr) for attr in _REQUIRED_B12X_API_ATTRS)


def _import_b12x_compact_launches(api_module: Any):
    """Resolve ``_compact_launches`` needed by b12x N64-repacked micro decode."""
    direct = getattr(api_module, "_compact_launches", None)
    if callable(direct):
        return direct

    candidates: list[str] = []
    api_name = getattr(api_module, "__name__", "")
    if api_name.endswith(".api"):
        candidates.append(api_name[: -len(".api")] + "._preparation")
    for fallback in (
        "b12x.moe.fused_moe._preparation",
        "flashinfer.experimental.b12x.moe.fused_moe._preparation",
    ):
        if fallback not in candidates:
            candidates.append(fallback)

    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "_compact_launches", None)
        if callable(fn):
            return fn
    return None


def clear_b12x_caches() -> None:
    """Clear SGLang's cached b12x scratch plans (primarily for unit tests)."""
    _B12X_SCRATCH_PLAN_CACHE.clear()


@dataclass
class B12xMxfp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload for b12x W4A8 MXFP4 fused MoE (SM120/SM121)."""

    prepared_experts: Any
    weight_plan: Any
    swiglu_limit: Optional[float] = None
    params_dtype: torch.dtype = torch.bfloat16


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _weight_plan_cache_key(weight_plan: Any) -> Any:
    try:
        hash(weight_plan)
        return weight_plan
    except TypeError:
        return id(weight_plan)


def _get_or_create_scratch_plan(
    api: Any,
    *,
    weight_plan: Any,
    num_topk: int,
    device: torch.device,
    swiglu_limit: Optional[float],
    bucket_tokens: int,
) -> tuple[Any, Any]:
    cache_key = (
        _weight_plan_cache_key(weight_plan),
        int(num_topk),
        str(device),
        swiglu_limit,
        int(bucket_tokens),
    )
    cached = _B12X_SCRATCH_PLAN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # SGLang computes topk_ids/topk_weights outside b12x, so route_num_experts=0
    # avoids allocating unused internal routing workspace.
    caps = api.Caps(
        max_tokens=int(bucket_tokens),
        num_topk=int(num_topk),
        device=device,
        weight_plan=weight_plan,
        quant_mode="w4a8_mx",
        route_num_experts=0,
        swiglu_limit=swiglu_limit,
    )
    scratch_plan = api.plan(caps)

    # b12x TPMoEScratchPlan.bind() leaves compact_launches=None, while b12x_moe_fp4
    # requires prepared compact_launches on the SM120 N64-repacked micro decode path
    # (n % 128 == 64, e.g. TP8 288 -> 320). Compute and cache them alongside the plan.
    compact_launches = None
    launch_plan = getattr(scratch_plan, "launch_plan", None)
    if (
        launch_plan is not None
        and getattr(launch_plan, "implementation", None) == "micro"
        and getattr(launch_plan, "quant_mode", None) == "w4a8_mx"
        and int(getattr(launch_plan, "n", 0)) % 128 == 64
    ):
        compact_fn = _import_b12x_compact_launches(api)
        if compact_fn is not None:
            compact_launches = compact_fn(launch_plan, scratch_plan.caps)

    entry = (scratch_plan, compact_launches)
    _B12X_SCRATCH_PLAN_CACHE[cache_key] = entry
    return entry


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _get_shared_scratch(scratch_plan: Any, device: torch.device) -> torch.Tensor:
    layout = getattr(scratch_plan, "layout", None)
    if layout is not None and hasattr(layout, "total_nbytes"):
        needed_bytes = max(int(layout.total_nbytes), 1)
    else:
        specs = scratch_plan.shapes_and_dtypes()
        needed_bytes = max(
            sum(
                math.prod(shape) * torch.empty((), dtype=dtype).element_size()
                for shape, dtype in specs
            ),
            1,
        )

    if _is_stream_capturing(device):
        # Allocate graph-scoped scratch from CudaGraphRunner's graph memory pool
        # so captured decode graphs never bake in the address of eager's grow-only
        # shared buffer (which reallocates on larger prefills and would otherwise
        # cause use-after-free on graph replay), and graph-pool tensors never leak
        # into get_resources().buffers.
        with torch.inference_mode(False):
            return torch.empty(needed_bytes, dtype=torch.uint8, device=device)

    buffers = get_resources().buffers
    buf_key = f"b12x_moe_scratch:{device}"
    buf = buffers.get(buf_key)
    if (
        buf is None
        or buf.device != device
        or buf.dtype != torch.uint8
        or buf.numel() < needed_bytes
    ):
        # Allocate outside inference_mode so scratch remains writable during
        # eager execution.
        with torch.inference_mode(False):
            buf = torch.empty(needed_bytes, dtype=torch.uint8, device=device)
        buffers[buf_key] = buf
    return buf[:needed_bytes]


def _bind_and_run(
    api: Any,
    *,
    scratch_plan: Any,
    compact_launches: Any,
    scratch: torch.Tensor,
    a: torch.Tensor,
    experts: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
) -> None:
    binding = scratch_plan.bind(
        scratch=scratch,
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
        input_scales_static=True,
    )
    if (
        compact_launches is not None
        and getattr(binding, "compact_launches", None) is None
    ):
        if is_dataclass(binding):
            binding = replace(binding, compact_launches=compact_launches)
        else:
            binding.compact_launches = compact_launches
    api.run(binding=binding)


@register_fused_func("none", "b12x")
def fused_experts_none_to_b12x(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """Execute MXFP4 W4A8 MoE via b12x on consumer Blackwell (SM120/SM121)."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if not isinstance(quant_info, B12xMxfp4MoeQuantInfo):
        raise TypeError(
            f"Unexpected quant_info type for b12x MoE runner: {type(quant_info)}"
        )

    x = dispatch_output.hidden_states
    if x.shape[0] == 0:
        return StandardCombineInput(hidden_states=x)

    topk_output = dispatch_output.topk_output
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()

    if not x.is_contiguous():
        x = x.contiguous()

    topk_weights = topk_output.topk_weights
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    topk_ids = topk_output.topk_ids
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()

    # b12x w4a8_phase2 accumulates via atomic scatter_add_bf16x2 and CUDA graph
    # capture requires a caller-owned output buffer, so output MUST be
    # zero-initialized before binding.
    output = torch.zeros_like(x)

    api = _import_b12x_fused_moe_api()
    m = int(x.shape[0])
    num_topk = int(topk_ids.shape[1])
    device = _normalize_device(x.device)
    bucket_tokens = _next_power_of_2(m)

    scratch_plan, compact_launches = _get_or_create_scratch_plan(
        api,
        weight_plan=quant_info.weight_plan,
        num_topk=num_topk,
        device=device,
        swiglu_limit=quant_info.swiglu_limit,
        bucket_tokens=bucket_tokens,
    )

    launch_plan = getattr(scratch_plan, "launch_plan", None)
    if (
        launch_plan is not None
        and getattr(launch_plan, "implementation", None) == "dynamic"
        and m > int(launch_plan.max_tokens_per_launch)
    ):
        chunk_limit = max(1, int(launch_plan.max_tokens_per_launch))
        chunk_bucket = min(chunk_limit, _next_power_of_2(min(m, chunk_limit)))
        chunk_plan, chunk_compact = _get_or_create_scratch_plan(
            api,
            weight_plan=quant_info.weight_plan,
            num_topk=num_topk,
            device=device,
            swiglu_limit=quant_info.swiglu_limit,
            bucket_tokens=chunk_bucket,
        )
        chunk_launch_plan = getattr(chunk_plan, "launch_plan", None)
        if chunk_launch_plan is not None and hasattr(
            chunk_launch_plan, "max_tokens_per_launch"
        ):
            chunk_limit = min(
                chunk_limit, max(1, int(chunk_launch_plan.max_tokens_per_launch))
            )
        chunk_scratch = _get_shared_scratch(chunk_plan, device)
        for start in range(0, m, chunk_limit):
            end = min(start + chunk_limit, m)
            _bind_and_run(
                api,
                scratch_plan=chunk_plan,
                compact_launches=chunk_compact,
                scratch=chunk_scratch,
                a=x[start:end],
                experts=quant_info.prepared_experts,
                topk_weights=topk_weights[start:end],
                topk_ids=topk_ids[start:end],
                output=output[start:end],
            )
    else:
        scratch = _get_shared_scratch(scratch_plan, device)
        _bind_and_run(
            api,
            scratch_plan=scratch_plan,
            compact_launches=compact_launches,
            scratch=scratch,
            a=x,
            experts=quant_info.prepared_experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
        )

    return StandardCombineInput(hidden_states=output)
