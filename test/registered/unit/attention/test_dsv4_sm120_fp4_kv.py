"""CPU unit tests for DeepSeek-V4.1 FP4 compressed KV cache (`KVLayout.V41_FP4`) on SM120.

Covers:
1. KV layout pair validation, `resolve_compressed_kv_layout` (`V4` + `"fp4"` -> `V41_FP4`
   strictly for `c1`/`c2` ratios `(1, 2)` while keeping `c4`/`c128` `(4, 128)` and `"auto"`
   as lossless `V4`), `select_dsv4_kv_layout`, and `288 B/tok` vs `585 B/tok` pool sizing.
2. Pure-PyTorch SM120 fallback (`_gather_and_dequant` + `_sm120_sparse_decode_fwd`) with
   `(V4 main, V41_FP4 extra)` against the `dsv41_kv_quant_reference` oracle across padded
   page sizes, `-0.0` E2M1 codes, `topk_length`, `-1` indices, empty-KV rows, `attn_sink`,
   `T > 64`, and `s_q > 1` verify shapes.
3. Hybrid SM120 `flashinfer` mode (FlashInfer SWA returning base-2 `out_lse` with
   `extra_kv_cache=None` and `attn_sink=None` + Triton `V41_FP4` returning base-e `lse_extra`,
   merged in natural-log space with `attn_sink` applied once) for both decode (`T <= 64`)
   and prefill/verify (`T > 64`), plus `-inf` / uninitialized-buffer NaN-safety and static
   AST argument verification of `_tiled_sparse_v41_fp4_kernel`.
"""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.util
import math
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PYTHON_ROOT = _REPO_ROOT / "python"
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except Exception:  # pragma: no cover - minimal dev env without full sglang extras

    def register_cpu_ci(*_args, **_kwargs):
        return None


register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# Scoped module loader for minimal CPU-only dev environments (no triton/msgspec)
# ---------------------------------------------------------------------------

_SAVED_SYS_MODULES: dict[str, types.ModuleType | None] = {}
_INSTALLED_META_FINDERS: list[object] = []


def _record_module(name: str) -> None:
    if name not in _SAVED_SYS_MODULES:
        _SAVED_SYS_MODULES[name] = sys.modules.get(name)


def _load_file_module(mod_name: str, rel_path: str) -> types.ModuleType:
    existing = sys.modules.get(mod_name)
    if existing is not None and getattr(existing, "__file__", None):
        return existing
    _record_module(mod_name)
    full_path = _PYTHON_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(full_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_pkg_shell(pkg_name: str, rel_dir: str) -> types.ModuleType:
    existing = sys.modules.get(pkg_name)
    if existing is not None:
        return existing
    _record_module(pkg_name)
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(_PYTHON_ROOT / rel_dir)]
    pkg.__package__ = pkg_name
    pkg.__spec__ = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
    sys.modules[pkg_name] = pkg
    return pkg


class _StubBase:
    def __init_subclass__(cls, **_kwargs):
        super().__init_subclass__()


class _PassThroughMockModule(types.ModuleType):
    def __init__(self, name: str):
        super().__init__(name)
        self.__path__ = []
        self.__package__ = name
        self.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        child_name = f"{self.__name__}.{item}"
        if child_name in sys.modules:
            return sys.modules[child_name]
        _record_module(child_name)
        if item[:1].isupper():
            meta = type(
                f"_{item}Meta",
                (type,),
                {"__getattr__": lambda cls, attr: f"{cls.__name__}.{attr}"},
            )
            cls = meta(item, (_StubBase,), {"__module__": self.__name__})
            setattr(self, item, cls)
            return cls
        child = _PassThroughMockModule(child_name)
        sys.modules[child_name] = child
        setattr(self, item, child)
        return child

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


def _install_minimal_stubs_if_needed() -> None:
    if importlib.util.find_spec("triton") is None and "triton" not in sys.modules:
        _record_module("triton")
        _record_module("triton.language")
        tri = _PassThroughMockModule("triton")
        tri.cdiv = lambda a, b: -(a // -b)
        tri.next_power_of_2 = lambda n: (1 << (n - 1).bit_length()) if n > 0 else 1
        tri.Config = lambda kwargs=None, num_warps=4, num_stages=2, **_e: SimpleNamespace(
            kwargs=kwargs or {}, num_warps=num_warps, num_stages=num_stages
        )
        tl = _PassThroughMockModule("triton.language")
        tl.constexpr = lambda v=None: v
        tri.language = tl
        sys.modules["triton"] = tri
        sys.modules["triton.language"] = tl

    if importlib.util.find_spec("flashinfer") is None and "flashinfer" not in sys.modules:
        for name in (
            "flashinfer",
            "flashinfer.mla",
            "flashinfer.mla._sparse_mla_sm120",
        ):
            _record_module(name)
            sys.modules[name] = _PassThroughMockModule(name)
        fi_sm120 = sys.modules["flashinfer.mla._sparse_mla_sm120"]
        fi_sm120._DECODE_MAX_TOKENS = 64
        fi_sm120._DECODE_DSV4_DISPATCH = {(8, False): None, (16, False): None, (64, False): None}
        fi_sm120._sparse_mla_sm120_paged_attention = lambda *a, **kw: None
        sys.modules["flashinfer"].mla = sys.modules["flashinfer.mla"]
        sys.modules["flashinfer.mla"]._sparse_mla_sm120 = fi_sm120


_MODULES: dict[str, types.ModuleType] = {}
_ORIG_TORCH_FULL_LIKE = None
_ORIG_TORCH_WHERE = None


def _install_torch_fp8_full_like_compat_if_needed() -> None:
    """PyTorch 2.3 CPU lacks `fill_cpu`/`where_cpu` for `float8_e4m3fn`; shim if needed."""
    global _ORIG_TORCH_FULL_LIKE, _ORIG_TORCH_WHERE
    probe = torch.zeros((1,), dtype=torch.uint8).view(torch.float8_e4m3fn)
    cond = torch.tensor([False])
    try:
        torch.where(cond, torch.full_like(probe, float("nan")), probe)
        return
    except RuntimeError:
        pass

    _ORIG_TORCH_FULL_LIKE = torch.full_like
    _ORIG_TORCH_WHERE = torch.where

    def _compat_full_like(input_tensor, fill_value, *args, **kwargs):
        target_dtype = kwargs.get("dtype", input_tensor.dtype)
        target_device = kwargs.get("device", input_tensor.device)
        if (
            target_dtype == torch.float8_e4m3fn
            and torch.device(target_device).type == "cpu"
        ):
            f32_kwargs = dict(kwargs)
            f32_kwargs["dtype"] = torch.float32
            return _ORIG_TORCH_FULL_LIKE(
                input_tensor, fill_value, *args, **f32_kwargs
            ).to(torch.float8_e4m3fn)
        return _ORIG_TORCH_FULL_LIKE(input_tensor, fill_value, *args, **kwargs)

    def _compat_where(*args, **kwargs):
        if (
            len(args) == 3
            and isinstance(args[1], torch.Tensor)
            and isinstance(args[2], torch.Tensor)
            and args[1].dtype == torch.float8_e4m3fn
            and args[2].dtype == torch.float8_e4m3fn
            and args[1].device.type == "cpu"
        ):
            return _ORIG_TORCH_WHERE(
                args[0], args[1].view(torch.uint8), args[2].view(torch.uint8)
            ).view(torch.float8_e4m3fn)
        return _ORIG_TORCH_WHERE(*args, **kwargs)

    torch.full_like = _compat_full_like
    torch.where = _compat_where


def setUpModule() -> None:
    _install_torch_fp8_full_like_compat_if_needed()
    _install_minimal_stubs_if_needed()

    has_full_deps = (
        importlib.util.find_spec("msgspec") is not None
        and importlib.util.find_spec("pybase64") is not None
    )
    if not has_full_deps:
        # Build lightweight package shells so leaf modules can be imported cleanly
        # without executing unrelated top-level package initializers.
        _ensure_pkg_shell("sglang", "sglang")
        _ensure_pkg_shell("sglang.kernels", "sglang/kernels")
        _ensure_pkg_shell("sglang.kernels.ops", "sglang/kernels/ops")
        _ensure_pkg_shell("sglang.kernels.ops.attention", "sglang/kernels/ops/attention")
        _ensure_pkg_shell(
            "sglang.kernels.ops.attention.dsv4", "sglang/kernels/ops/attention/dsv4"
        )
        _ensure_pkg_shell(
            "sglang.kernels.ops.quantization", "sglang/kernels/ops/quantization"
        )
        _ensure_pkg_shell("sglang.kernels.ops.kvcache", "sglang/kernels/ops/kvcache")
        _ensure_pkg_shell("sglang.srt", "sglang/srt")
        _ensure_pkg_shell("sglang.srt.utils", "sglang/srt/utils")
        _ensure_pkg_shell("sglang.srt.mem_cache", "sglang/srt/mem_cache")
        _ensure_pkg_shell("sglang.srt.model_executor", "sglang/srt/model_executor")
        _ensure_pkg_shell("sglang.test", "sglang/test")
        _ensure_pkg_shell("sglang.test.kernels", "sglang/test/kernels")
        _ensure_pkg_shell(
            "sglang.test.kernels.deepseek_v4", "sglang/test/kernels/deepseek_v4"
        )

        if "msgspec" not in sys.modules:
            _record_module("msgspec")
            msgspec_stub = _PassThroughMockModule("msgspec")
            msgspec_stub.Struct = _StubBase
            sys.modules["msgspec"] = msgspec_stub

        _load_file_module("sglang.srt.environ", "sglang/srt/environ.py")
        utils_pkg = sys.modules["sglang.srt.utils"]
        utils_pkg.is_hip = lambda: False
        utils_pkg.is_npu = lambda: False
        utils_pkg.is_gfx95_supported = lambda: False
        utils_pkg.ceil_div = lambda a, b: -(a // -b)

        _load_file_module(
            "sglang.kernels.ops.quantization.fp4_fake_quant",
            "sglang/kernels/ops/quantization/fp4_fake_quant.py",
        )
        _MODULES["kv_layout"] = _load_file_module(
            "sglang.kernels.ops.attention.dsv4.kv_layout",
            "sglang/kernels/ops/attention/dsv4/kv_layout.py",
        )
        _MODULES["ref"] = _load_file_module(
            "sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference",
            "sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py",
        )
        _MODULES["triton_mod"] = _load_file_module(
            "sglang.kernels.ops.attention.flash_mla_sm120_triton",
            "sglang/kernels/ops/attention/flash_mla_sm120_triton.py",
        )
        _MODULES["sm120_mod"] = _load_file_module(
            "sglang.kernels.ops.attention.flash_mla_sm120",
            "sglang/kernels/ops/attention/flash_mla_sm120.py",
        )

        # Stub unrelated kernel/runtime imports required by deepseek_v4_memory_pool.py
        for stub_mod_name in (
            "sglang.kernels.ops.attention.dsv4.kv_norm_rope_store",
            "sglang.kernels.ops.attention.dsv4.unified_kv_kernels",
            "sglang.kernels.ops.kvcache.dsv4_c128_cleanup",
            "sglang.kernels.ops.kvcache.dsv4_main_kv_store",
            "sglang.srt.constants",
            "sglang.srt.layers",
            "sglang.srt.layers.attention",
            "sglang.srt.layers.attention.hip_flash_mla",
            "sglang.srt.layers.deep_gemm_wrapper",
            "sglang.srt.layers.deep_gemm_wrapper.configurer",
            "sglang.srt.mem_cache.base_hisparse_memory_pool",
            "sglang.srt.mem_cache.base_swa_memory_pool",
            "sglang.srt.mem_cache.deepseek_v4_buffer_info",
            "sglang.srt.mem_cache.deepseek_v4_compress_state",
            "sglang.srt.mem_cache.device_pool_info",
            "sglang.srt.mem_cache.hicache_storage",
            "sglang.srt.mem_cache.memory_pool",
            "sglang.srt.runtime_context",
        ):
            if stub_mod_name not in sys.modules:
                _record_module(stub_mod_name)
                sys.modules[stub_mod_name] = _PassThroughMockModule(stub_mod_name)

        dsv4_pkg = sys.modules["sglang.kernels.ops.attention.dsv4"]
        dsv4_pkg.fused_k_norm_rope_flashmla = None
        dsv4_pkg.fused_store_cache = None
        kvcache_pkg = sys.modules["sglang.kernels.ops.kvcache"]
        kvcache_pkg.dsa_index_k_cache = None
        kvcache_pkg.dsv4_main_kv_store = None
        sys.modules["sglang.srt.constants"].GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
        sys.modules[
            "sglang.srt.layers.deep_gemm_wrapper.configurer"
        ].DEEPGEMM_PAGED_SPARSE_MQA_LOGITS = False
        def _kv_cache_init(
            self,
            size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            start_layer=None,
            end_layer=None,
        ):
            from contextlib import nullcontext

            self.size = size
            self.page_size = page_size
            self.dtype = dtype
            self.store_dtype = torch.uint8
            self.layer_num = layer_num
            self.device = device
            self.enable_memory_saver = enable_memory_saver
            self.start_layer = 0 if start_layer is None else start_layer
            self.end_layer = layer_num if end_layer is None else end_layer
            self.custom_mem_pool = None
            self.memory_saver_adapter = SimpleNamespace(
                region=lambda *_a, **_kw: nullcontext()
            )

        sys.modules["sglang.srt.mem_cache.memory_pool"].KVCache = type(
            "KVCache",
            (),
            {"__init__": _kv_cache_init},
        )
        sys.modules["sglang.srt.runtime_context"].get_platform = lambda: SimpleNamespace(
            is_cuda=True, is_sm100=False, is_sm120=True
        )
        sys.modules["sglang.srt.runtime_context"].get_exec = lambda: SimpleNamespace(
            kernel=SimpleNamespace(dsv4_attn_backend="flashmla")
        )
        _MODULES["mem_pool"] = _load_file_module(
            "sglang.srt.mem_cache.deepseek_v4_memory_pool",
            "sglang/srt/mem_cache/deepseek_v4_memory_pool.py",
        )

        # Stub unrelated imports of pool_configurator.py so we execute the real
        # `DSV4PoolConfigurator._get_paged_kv_bytes_per_token` method directly.
        for stub_mod_name in (
            "sglang.srt.arg_groups",
            "sglang.srt.arg_groups.model_override_base",
            "sglang.srt.arg_groups.model_overrides",
            "sglang.srt.arg_groups.model_overrides.deepseek_v4",
            "sglang.srt.configs",
            "sglang.srt.configs.hybrid_arch",
            "sglang.srt.configs.model_config",
            "sglang.srt.layers.dcp",
            "sglang.srt.layers.dcp.layout",
            "sglang.srt.mem_cache.allocation_sizing",
            "sglang.srt.mem_cache.page_interleave",
            "sglang.srt.utils.common",
            "sglang.srt.utils.device",
        ):
            if stub_mod_name not in sys.modules:
                _record_module(stub_mod_name)
                sys.modules[stub_mod_name] = _PassThroughMockModule(stub_mod_name)

        sys.modules[
            "sglang.srt.arg_groups.model_overrides.deepseek_v4"
        ].DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.25
        sys.modules["sglang.srt.utils.common"].ceil_div = lambda a, b: -(a // -b)
        sys.modules["sglang.srt.utils.common"].ceil_align = (
            lambda a, b: -(a // -b) * b
        )
        sys.modules["sglang.srt.utils.device"].is_hip = lambda: False
        sys.modules["sglang.srt.utils.device"].is_npu = lambda: False
        sys.modules["sglang.srt.utils.device"].is_float4_e2m1fn_x2 = lambda: False

        _MODULES["pool_cfg"] = _load_file_module(
            "sglang.srt.model_executor.pool_configurator",
            "sglang/srt/model_executor/pool_configurator.py",
        )
    else:
        _MODULES["kv_layout"] = importlib.import_module(
            "sglang.kernels.ops.attention.dsv4.kv_layout"
        )
        _MODULES["ref"] = importlib.import_module(
            "sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference"
        )
        _MODULES["triton_mod"] = importlib.import_module(
            "sglang.kernels.ops.attention.flash_mla_sm120_triton"
        )
        _MODULES["sm120_mod"] = importlib.import_module(
            "sglang.kernels.ops.attention.flash_mla_sm120"
        )
        _MODULES["mem_pool"] = importlib.import_module(
            "sglang.srt.mem_cache.deepseek_v4_memory_pool"
        )
        _MODULES["pool_cfg"] = importlib.import_module(
            "sglang.srt.model_executor.pool_configurator"
        )


def tearDownModule() -> None:
    global _ORIG_TORCH_FULL_LIKE, _ORIG_TORCH_WHERE
    if _ORIG_TORCH_FULL_LIKE is not None:
        torch.full_like = _ORIG_TORCH_FULL_LIKE
        _ORIG_TORCH_FULL_LIKE = None
    if _ORIG_TORCH_WHERE is not None:
        torch.where = _ORIG_TORCH_WHERE
        _ORIG_TORCH_WHERE = None
    for mod_name, prev in reversed(list(_SAVED_SYS_MODULES.items())):
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
    _SAVED_SYS_MODULES.clear()


# ---------------------------------------------------------------------------
# Synthetic cache builders & exact mathematical references
# ---------------------------------------------------------------------------


def _build_v4_cache(
    num_pages: int,
    page_size: int,
    *,
    seed: int = 0,
    pad_align: int = 576,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a paged `KVLayout.V4` (`584 B/tok`) buffer + exact `[num_pages, page_size, 512]` bf16 reference."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    nope_dim, rope_dim, num_tiles, tile_size = 448, 64, 7, 64
    data_stride, scale_stride, bpt = 576, 8, 584
    raw_bytes = page_size * bpt
    page_bytes = -(-raw_bytes // pad_align) * pad_align

    nope_bytes = torch.randint(
        0, 0x70, (num_pages, page_size, nope_dim), generator=g, dtype=torch.uint8
    )
    rope_bf16 = (
        torch.randn((num_pages, page_size, rope_dim), generator=g, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.bfloat16)
    )
    rope_bytes = rope_bf16.contiguous().view(torch.uint8)
    scale_bytes = torch.randint(
        122, 130, (num_pages, page_size, num_tiles), generator=g, dtype=torch.uint8
    )

    pages = torch.full((num_pages, page_bytes), 0xCD, dtype=torch.uint8)
    data_block = torch.cat([nope_bytes, rope_bytes], dim=-1).reshape(
        num_pages, page_size * data_stride
    )
    pages[:, : page_size * data_stride] = data_block

    scale_block = torch.zeros(
        (num_pages, page_size, scale_stride), dtype=torch.uint8
    )
    scale_block[:, :, :num_tiles] = scale_bytes
    pages[:, page_size * data_stride : raw_bytes] = scale_block.reshape(
        num_pages, page_size * scale_stride
    )

    k_cache = pages.view(torch.float8_e4m3fn).as_strided(
        (num_pages, page_size, 1, bpt),
        (page_bytes, bpt, bpt, 1),
    )

    nope_f32 = nope_bytes.view(torch.float8_e4m3fn).float()
    if hasattr(torch, "float8_e8m0fnu"):
        scale_f32 = scale_bytes.view(torch.float8_e8m0fnu).float()
    else:
        scale_f32 = torch.exp2(scale_bytes.float() - 127.0)
    nope_deq = (
        nope_f32.view(num_pages, page_size, num_tiles, tile_size)
        * scale_f32.view(num_pages, page_size, num_tiles, 1)
    ).view(num_pages, page_size, nope_dim)
    ref_tokens = torch.cat([nope_deq.to(torch.bfloat16), rope_bf16], dim=-1)
    return k_cache, ref_tokens


def _build_v41_fp4_cache(
    num_pages: int,
    page_size: int,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a paged `KVLayout.V41_FP4` (`288 B/tok`) view using the ground-truth oracle."""
    ref = _MODULES["ref"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    k_src = (
        torch.randn((num_pages, page_size, 512), generator=g, dtype=torch.float32)
        * 1.5
    )
    pages_u8 = ref.quantize_k_cache_v41_fp4(k_src)
    page_bytes = pages_u8.shape[1]
    bpt = 288
    # Fill any alignment tail `[page_size * 288 : page_bytes]` with non-zero sentinel
    # bytes to prove readers use `stride(0) == page_bytes` rather than `page_size * 288`.
    if page_bytes > page_size * bpt:
        pages_u8 = pages_u8.clone()
        pages_u8[:, page_size * bpt :] = 0xFE
    k_cache = pages_u8.view(torch.float8_e4m3fn).as_strided(
        (num_pages, page_size, 1, bpt),
        (page_bytes, bpt, bpt, 1),
    )
    ref_deq = ref.dequantize_k_cache_v41_fp4(pages_u8, page_size)
    return k_cache, ref_deq, pages_u8


def _cpu_split_kv_pages_to_64(
    kv_u8: torch.Tensor,
    src_pbs: int,
    touched_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch CPU equivalent of `_split_kv_pages_to_64` for `pbs=256 -> pbs=64`."""
    del touched_indices
    pbs_dst = 64
    if src_pbs == pbs_dst:
        return kv_u8
    assert src_pbs % pbs_dst == 0
    num_pages = kv_u8.shape[0]
    ratio = src_pbs // pbs_dst
    src_stride0 = kv_u8.stride(0)
    src_2d = torch.as_strided(kv_u8, (num_pages, src_stride0), (src_stride0, 1))

    data_per_sub = pbs_dst * 576
    scale_per_sub = pbs_dst * 8
    src_scale_off = src_pbs * 576
    dst_page_padded = 37440

    out = torch.zeros((num_pages * ratio, dst_page_padded), dtype=torch.uint8)
    for p in range(num_pages):
        for s in range(ratio):
            dp = p * ratio + s
            out[dp, :data_per_sub] = src_2d[
                p, s * data_per_sub : (s + 1) * data_per_sub
            ]
            out[dp, data_per_sub : data_per_sub + scale_per_sub] = src_2d[
                p, src_scale_off + s * scale_per_sub : src_scale_off + (s + 1) * scale_per_sub
            ]
    return out.as_strided((num_pages * ratio, pbs_dst, 1, 584), (dst_page_padded, 584, 584, 1))


def _e2m1_bitwise_cpu(code_u8: torch.Tensor) -> torch.Tensor:
    """Exact CPU replica of `_e2m1_code_to_fp32` bit logic in `flash_mla_sm120_triton.py`."""
    code = code_u8.to(torch.int32)
    m = code & 7
    e = m >> 1
    f = (m & 1).to(torch.float32)
    mag = torch.where(
        e == 0,
        0.5 * f,
        torch.exp2((e - 1).to(torch.float32)) * (1.0 + 0.5 * f),
    )
    sign = (code & 8) << 28
    bits = mag.view(torch.int32) | sign
    return bits.view(torch.float32)


def _emulate_triton_v41_fp4_on_cpu(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU emulator matching `_tiled_sparse_v41_fp4_kernel` addressing & even/odd math."""
    triton_mod = _MODULES["triton_mod"]
    q_flat, flat_indices, topk_len_flat, B, s_q, H, D, was_4d = (
        triton_mod._normalize_triton_query_inputs(q, indices, topk_length)
    )
    T = B * s_q
    topk = flat_indices.shape[1]
    raw_u8, page_size, page_bytes = triton_mod._flat_cache_uint8_view(k_cache)
    scale_section_off = page_size * 256
    log2e = 1.4426950408889634

    boffs = torch.arange(256, dtype=torch.long)
    scale_group_ids = boffs // 8

    out = torch.zeros((T, H, 512), dtype=torch.bfloat16)
    lse = torch.full((T, H), float("-inf"), dtype=torch.float32)

    for bid in range(T):
        valid_topk = topk
        if topk_len_flat is not None:
            valid_topk = int(max(0, min(int(topk_len_flat[bid].item()), topk)))
        row_idx = flat_indices[bid]
        pos = torch.arange(topk, dtype=torch.long)
        idx_valid = (pos < valid_topk) & (row_idx >= 0)

        safe_idx = torch.where(idx_valid, row_idx.long(), torch.zeros_like(pos))
        page_ids = safe_idx // page_size
        in_page = safe_idx % page_size
        data_bases = page_ids * page_bytes + in_page * 256
        scale_bases = page_ids * page_bytes + scale_section_off + in_page * 32

        packed = raw_u8[data_bases[:, None] + boffs[None, :]]  # [topk, 256]
        scales = (
            raw_u8[scale_bases[:, None] + scale_group_ids[None, :]]
            .view(torch.float8_e4m3fn)
            .float()
        )
        kv_even = torch.where(
            idx_valid[:, None], _e2m1_bitwise_cpu(packed & 0xF) * scales, 0.0
        )
        kv_odd = torch.where(
            idx_valid[:, None], _e2m1_bitwise_cpu((packed >> 4) & 0xF) * scales, 0.0
        )

        q_even = q_flat[bid, :, 0::2].float() * softmax_scale  # [H, 256]
        q_odd = q_flat[bid, :, 1::2].float() * softmax_scale  # [H, 256]

        scores = q_even @ kv_even.T + q_odd @ kv_odd.T  # [H, topk]
        if not bool(idx_valid.any()):
            continue

        scores_log2 = torch.where(idx_valid[None, :], scores * log2e, float("-inf"))
        m_i = scores_log2.amax(dim=-1)  # [H]
        p = torch.where(
            idx_valid[None, :], torch.exp2(scores_log2 - m_i[:, None]), 0.0
        )
        l_i = p.sum(dim=-1)  # [H]
        acc_even = (p @ kv_even) / l_i[:, None]
        acc_odd = (p @ kv_odd) / l_i[:, None]

        row_out = torch.empty((H, 512), dtype=torch.bfloat16)
        row_out[:, 0::2] = acc_even.to(torch.bfloat16)
        row_out[:, 1::2] = acc_odd.to(torch.bfloat16)
        out[bid] = row_out
        lse[bid] = m_i / log2e + torch.log(l_i)

    if was_4d:
        return out.reshape(B, s_q, H, 512), lse.reshape(B, s_q, H)
    return out, lse


def _math_reference_attention(
    q: torch.Tensor,
    swa_tokens: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_topk_length: torch.Tensor | None,
    extra_tokens: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_topk_length: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    head_dim_v: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ground-truth FP64 attention over oracle-dequantized SWA + extra KV + sink."""
    was_3d = q.ndim == 3
    if was_3d:
        q = q.unsqueeze(1)
    B, s_q, H, D = q.shape
    flat_swa = swa_tokens.reshape(-1, 512)
    swa_k = swa_indices.shape[-1]
    swa_idx = swa_indices.reshape(B, s_q, swa_k)
    swa_invalid = swa_idx < 0
    if swa_topk_length is not None:
        tlen = (
            swa_topk_length.reshape(B, s_q, 1)
            if swa_topk_length.numel() == B * s_q
            else swa_topk_length.reshape(B, 1, 1)
        )
        swa_invalid = swa_invalid | (
            torch.arange(swa_k).view(1, 1, swa_k) >= tlen
        )
    kv_list = [flat_swa[swa_idx.clamp(min=0).long()]]
    inv_list = [swa_invalid]

    if extra_tokens is not None and extra_indices is not None:
        flat_extra = extra_tokens.reshape(-1, 512)
        ext_k = extra_indices.shape[-1]
        ext_idx = extra_indices.reshape(B, s_q, ext_k)
        ext_invalid = ext_idx < 0
        if extra_topk_length is not None:
            elen = (
                extra_topk_length.reshape(B, s_q, 1)
                if extra_topk_length.numel() == B * s_q
                else extra_topk_length.reshape(B, 1, 1)
            )
            ext_invalid = ext_invalid | (
                torch.arange(ext_k).view(1, 1, ext_k) >= elen
            )
        kv_list.append(flat_extra[ext_idx.clamp(min=0).long()])
        inv_list.append(ext_invalid)

    kv_all = torch.cat(kv_list, dim=2).to(torch.float64)
    inv_all = torch.cat(inv_list, dim=2)
    kv_all[inv_all] = 0.0

    q_f64 = q[..., :512].to(torch.float64)
    scores = torch.einsum("bshd,bstd->bsht", q_f64, kv_all) * float(softmax_scale)
    scores = scores.masked_fill(inv_all.unsqueeze(2), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [B, s_q, H]

    if attn_sink is not None:
        final_lse = torch.logaddexp(
            lse, attn_sink.to(torch.float64).view(1, 1, H).expand_as(lse)
        )
    else:
        final_lse = lse

    empty = ~torch.isfinite(lse)
    denom = torch.where(empty, torch.zeros_like(final_lse), final_lse)
    weights = torch.where(
        inv_all.unsqueeze(2) | empty.unsqueeze(-1),
        torch.zeros_like(scores),
        torch.exp(scores - denom.unsqueeze(-1)),
    )
    out = torch.einsum("bsht,bstv->bshv", weights, kv_all[..., :head_dim_v])
    out[empty.unsqueeze(-1).expand_as(out)] = 0.0

    if was_3d:
        return out.squeeze(1).to(torch.bfloat16), final_lse.squeeze(1).to(torch.float32)
    return out.to(torch.bfloat16), final_lse.permute(0, 2, 1).to(torch.float32)


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestDSV4SM120FP4KVLayoutAndPool(unittest.TestCase):
    def test_kv_layout_pair_and_token_bytes(self):
        kv_mod = _MODULES["kv_layout"]
        KVLayout = kv_mod.KVLayout
        is_valid = kv_mod.is_valid_kv_layout_pair

        self.assertTrue(is_valid(KVLayout.V4, KVLayout.V4))
        self.assertTrue(is_valid(KVLayout.V4, KVLayout.V41_FP4))
        self.assertFalse(is_valid(KVLayout.V4, KVLayout.V41))
        self.assertFalse(is_valid(KVLayout.V4, KVLayout.V41_FP4_NEW))
        self.assertTrue(is_valid(KVLayout.V41, KVLayout.V41_FP4))

        self.assertEqual(KVLayout.V4.bytes_per_token, 584)
        self.assertEqual(KVLayout.V41_FP4.bytes_per_token, 288)

    def test_resolve_compressed_kv_layout_strict_c1_c2_only(self):
        KVLayout = _MODULES["kv_layout"].KVLayout
        resolve = _MODULES["mem_pool"].resolve_compressed_kv_layout

        # V4 + "fp4": ONLY c1 (ratio=1) and c2 (ratio=2) become V41_FP4 (288 B/tok);
        # c4 (ratio=4) and c128 (ratio=128) MUST remain V4 (584 B/tok).
        self.assertIs(resolve(KVLayout.V4, 1, "fp4"), KVLayout.V41_FP4)
        self.assertIs(resolve(KVLayout.V4, 2, "fp4"), KVLayout.V41_FP4)
        self.assertIs(resolve(KVLayout.V4, 4, "fp4"), KVLayout.V4)
        self.assertIs(resolve(KVLayout.V4, 128, "fp4"), KVLayout.V4)

        # Default "auto" / None / "fp8" keep lossless V4 across all ratios.
        for opt in (None, "auto", "fp8"):
            for ratio in (1, 2, 4, 128):
                with self.subTest(option=opt, ratio=ratio):
                    self.assertIs(resolve(KVLayout.V4, ratio, opt), KVLayout.V4)

        with self.assertRaises((AssertionError, ValueError)):
            resolve(KVLayout.V4, 2, "int4")

        # Existing SM100 V41 semantics remain unchanged.
        self.assertIs(resolve(KVLayout.V41, 1, None), KVLayout.V41_FP4)
        self.assertIs(resolve(KVLayout.V41, 2, None), KVLayout.V41_FP4)
        self.assertIs(resolve(KVLayout.V41, 4, None), KVLayout.V41)
        self.assertIs(resolve(KVLayout.V41, 128, None), KVLayout.V41)

    def test_select_dsv4_kv_layout_sm120_env_options(self):
        KVLayout = _MODULES["kv_layout"].KVLayout
        mem_pool = _MODULES["mem_pool"]
        flashmla_exec = SimpleNamespace(
            kernel=SimpleNamespace(dsv4_attn_backend="flashmla")
        )

        # Explicitly mock SM120 CUDA device capability (12, 0) so this test is
        # deterministic on CPU, SM90, SM100, and SM120 CI runners alike.
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "cuda", "12.8"),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ),
            mock.patch.object(mem_pool, "_is_hip", False),
            mock.patch.object(mem_pool, "get_exec", return_value=flashmla_exec),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_DSV4_KV_LAYOUT": "auto",
                    "SGLANG_DSV4_COMPRESSED_KV_LAYOUT": "auto",
                },
                clear=False,
            ),
        ):
            self.assertEqual(mem_pool.select_dsv4_kv_layout(), (KVLayout.V4, None))

        for kv_env in ("auto", "v4"):
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.version, "cuda", "12.8"),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(12, 0)
                ),
                mock.patch.object(mem_pool, "_is_hip", False),
                mock.patch.object(mem_pool, "get_exec", return_value=flashmla_exec),
                mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_DSV4_KV_LAYOUT": kv_env,
                        "SGLANG_DSV4_COMPRESSED_KV_LAYOUT": "fp4",
                    },
                    clear=False,
                ),
            ):
                self.assertEqual(
                    mem_pool.select_dsv4_kv_layout(), (KVLayout.V4, "fp4")
                )

        # Verify SM100 (10, 0) auto selection remains V41.
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "cuda", "12.8"),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 0)
            ),
            mock.patch.object(mem_pool, "_is_hip", False),
            mock.patch.object(mem_pool, "get_exec", return_value=flashmla_exec),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_DSV4_KV_LAYOUT": "auto",
                    "SGLANG_DSV4_COMPRESSED_KV_LAYOUT": "auto",
                },
                clear=False,
            ),
        ):
            self.assertEqual(mem_pool.select_dsv4_kv_layout(), (KVLayout.V41, "auto"))

    def test_pool_configurator_and_single_kv_pool_bytes_per_token(self):
        KVLayout = _MODULES["kv_layout"].KVLayout
        mem_pool = _MODULES["mem_pool"]
        pool_cfg = _MODULES["pool_cfg"]
        DSV4PoolConfigurator = pool_cfg.DSV4PoolConfigurator
        DeepSeekV4SingleKVPool = mem_pool.DeepSeekV4SingleKVPool

        dummy_cfg = object.__new__(DSV4PoolConfigurator)
        dummy_cfg._unified = False
        dummy_cfg.page_size = 256
        dummy_cfg.kv_bytes = 584
        dummy_cfg.low_ratio_index_bytes = 132.0
        flashmla_exec = SimpleNamespace(
            kernel=SimpleNamespace(dsv4_attn_backend="flashmla")
        )

        # With (KVLayout.V4, "fp4"), c1 and c2 drop 585.0 -> 288.0 B/tok while
        # SWA (0), c4 (4), and c128 (128) keep V4 sizing.
        with (
            mock.patch.object(pool_cfg, "get_exec", return_value=flashmla_exec),
            mock.patch.object(
                mem_pool, "select_dsv4_kv_layout", return_value=(KVLayout.V4, "fp4")
            ),
        ):
            bpt_swa = DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 0)
            bpt_c1 = DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 1)
            bpt_c2 = DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 2)
            bpt_c4 = DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 4)
            bpt_c128 = DSV4PoolConfigurator._get_paged_kv_bytes_per_token(
                dummy_cfg, 128
            )
            full_c1_fp4 = DSV4PoolConfigurator._compressed_bytes_per_full_token(
                dummy_cfg, 1
            )
            full_c2_fp4 = DSV4PoolConfigurator._compressed_bytes_per_full_token(
                dummy_cfg, 2
            )

        self.assertEqual(bpt_swa, 585.0)  # ceil_align(256*584, 576)/256 = 149760/256
        self.assertEqual(bpt_c1, 288.0)  # ceil_align(256*288, 256)/256 = 73728/256
        self.assertEqual(bpt_c2, 288.0)  # ceil_align(128*288, 256)/128 = 36864/128
        self.assertEqual(bpt_c4, 585.0)  # ceil_align(64*584, 576)/64   = 37440/64
        self.assertEqual(bpt_c128, 864.0)  # ceil_align(2*584, 576)/2    = 1728/2
        self.assertEqual(full_c1_fp4, (288.0 + 132.0) / 1)
        self.assertEqual(full_c2_fp4, (288.0 + 132.0) / 2)

        # With default (KVLayout.V4, None), c1 and c2 remain 585.0 B/tok.
        with (
            mock.patch.object(pool_cfg, "get_exec", return_value=flashmla_exec),
            mock.patch.object(
                mem_pool, "select_dsv4_kv_layout", return_value=(KVLayout.V4, None)
            ),
        ):
            self.assertEqual(
                DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 1), 585.0
            )
            self.assertEqual(
                DSV4PoolConfigurator._get_paged_kv_bytes_per_token(dummy_cfg, 2), 585.0
            )

        # Verify DeepSeekV4SingleKVPool buffer shapes and padded page strides on CPU,
        # including the exact `[:, : page_size * 288].view(-1, page_size, 1, 288)`
        # non-contiguous view constructed by `deepseek_v4_backend.py`.
        for page_size, expected_page_bytes in (
            (256, 73728),
            (128, 36864),
            (64, 18432),
            (10, 3072),  # 10 * 288 = 2880 -> padded to 256-byte multiple 3072
        ):
            with self.subTest(page_size=page_size):
                single_pool = DeepSeekV4SingleKVPool(
                    size=page_size * 2,
                    page_size=page_size,
                    dtype=torch.float8_e4m3fn,
                    qk_nope_head_dim=448,
                    qk_rope_head_dim=64,
                    layer_num=1,
                    device="cpu",
                    enable_memory_saver=False,
                    kv_layout=KVLayout.V41_FP4,
                )
                self.assertEqual(single_pool.get_bytes_per_token(), 288)
                self.assertEqual(
                    single_pool.bytes_per_page_padded, expected_page_bytes
                )
                k_buf = single_pool.get_key_buffer(0)
                self.assertEqual(k_buf.shape[1], expected_page_bytes)
                extra_view = k_buf[:, : page_size * 288].view(-1, page_size, 1, 288)
                self.assertEqual(extra_view.shape[-3:], (page_size, 1, 288))
                self.assertEqual(extra_view.stride(0), expected_page_bytes)


class TestSM120PyTorchFallbackV41FP4(unittest.TestCase):
    def test_gather_and_dequant_v41_fp4_bit_exact_with_oracle(self):
        sm120_mod = _MODULES["sm120_mod"]
        ref = _MODULES["ref"]

        for page_size in (256, 128, 64, 10):
            with self.subTest(page_size=page_size):
                num_pages = 3
                k_cache, ref_deq, _ = _build_v41_fp4_cache(
                    num_pages, page_size, seed=100 + page_size
                )
                all_ids = torch.arange(
                    num_pages * page_size, dtype=torch.int32
                ).reshape(num_pages, page_size)
                got = sm120_mod._gather_and_dequant(k_cache, all_ids, page_size)
                self.assertEqual(got.shape, (num_pages, page_size, 512))
                self.assertTrue(torch.equal(got, ref_deq))

        # Explicit check for all 16 E2M1 codes (including 0x8 == -0.0) in both low & high nibbles.
        page_size = 4
        page_bytes = 256 * 5
        pages_u8 = torch.zeros((1, page_bytes), dtype=torch.uint8)
        codes = torch.arange(512, dtype=torch.uint8) % 16
        packed = codes[0::2] | (codes[1::2] << 4)
        pages_u8[0, :256] = packed
        # Positive finite E4M3 scales
        scales_f8 = torch.linspace(0.5, 4.0, 32, dtype=torch.float32).to(
            torch.float8_e4m3fn
        )
        pages_u8[0, page_size * 256 : page_size * 256 + 32] = scales_f8.view(
            torch.uint8
        )
        k_cache = pages_u8.view(torch.float8_e4m3fn).as_strided(
            (1, page_size, 1, 288), (page_bytes, 288, 288, 1)
        )
        got0 = sm120_mod._gather_and_dequant(
            k_cache, torch.tensor([[0]], dtype=torch.int32), page_size
        )[0, 0]
        oracle0 = ref.dequantize_k_cache_v41_fp4(pages_u8, page_size)[0, 0]
        self.assertTrue(torch.equal(got0.view(torch.int16), oracle0.view(torch.int16)))
        # Code index 8 -> -0.0 must keep signbit == True
        self.assertTrue(bool(torch.signbit(got0[8]).item()))
        self.assertEqual(float(got0[8].item()), 0.0)

    def test_sm120_sparse_decode_fwd_dual_cache_and_edge_cases(self):
        sm120_mod = _MODULES["sm120_mod"]
        g = torch.Generator(device="cpu").manual_seed(2026)

        swa_cache, swa_ref = _build_v4_cache(2, 64, seed=11)
        extra_cache, extra_ref, _ = _build_v41_fp4_cache(3, 128, seed=22)

        # Case 1: Mixed valid / partial / -1 / empty-KV rows, with and without attn_sink
        B, s_q, H, D = 5, 1, 8, 512
        q = torch.randn((B, s_q, H, D), generator=g).clamp(-1.5, 1.5).to(torch.bfloat16)
        swa_idx = torch.randint(0, 128, (B, s_q, 24), generator=g, dtype=torch.int32)
        ext_idx = torch.randint(0, 384, (B, s_q, 40), generator=g, dtype=torch.int32)
        # Inject -1 invalid entries
        swa_idx[0, 0, 15:] = -1
        ext_idx[1, 0, ::3] = -1
        # Row 2: SWA empty (topk_len=0), extra valid
        # Row 3: SWA valid, extra empty (all -1)
        ext_idx[3] = -1
        # Row 4: BOTH SWA and extra completely empty!
        swa_idx[4] = -1
        ext_idx[4] = -1

        swa_len = torch.tensor([20, 24, 0, 12, 0], dtype=torch.int32)
        ext_len = torch.tensor([32, 40, 25, 10, 0], dtype=torch.int32)
        sm_scale = D ** (-0.5)

        for sink in (
            None,
            torch.linspace(-2.0, 1.5, H, dtype=torch.float32),
            torch.tensor(
                [float("-inf"), -1.0, 0.0, 2.0, -0.5, 1.0, -3.0, 0.5],
                dtype=torch.float32,
            ),
        ):
            with self.subTest(has_sink=sink is not None):
                got_out, got_lse = sm120_mod._sm120_sparse_decode_fwd(
                    q,
                    swa_cache,
                    swa_idx,
                    swa_len,
                    sink,
                    head_dim_v=D,
                    softmax_scale=sm_scale,
                    extra_k_cache=extra_cache,
                    extra_indices=ext_idx,
                    extra_topk_length=ext_len,
                )
                ref_out, ref_lse = _math_reference_attention(
                    q,
                    swa_ref,
                    swa_idx,
                    swa_len,
                    extra_ref,
                    ext_idx,
                    ext_len,
                    sink,
                    head_dim_v=D,
                    softmax_scale=sm_scale,
                )
                self.assertFalse(bool(torch.isnan(got_out).any()))
                self.assertFalse(bool(torch.isnan(got_lse).any()))
                # Empty row 4: exact zero output, LSE == -inf (no sink) or attn_sink
                self.assertTrue(bool((got_out[4] == 0).all()))
                if sink is None:
                    self.assertTrue(bool(torch.isneginf(got_lse[4, :, 0]).all()))
                else:
                    torch.testing.assert_close(
                        got_lse[4, :, 0], sink, atol=1e-6, rtol=1e-6
                    )
                torch.testing.assert_close(
                    got_out.float(), ref_out.float(), atol=1.6e-2, rtol=1.6e-2
                )
                finite_mask = torch.isfinite(ref_lse)
                torch.testing.assert_close(
                    got_lse[finite_mask], ref_lse[finite_mask], atol=1e-5, rtol=1e-5
                )
                self.assertTrue(
                    torch.equal(torch.isneginf(got_lse), torch.isneginf(ref_lse))
                )

    def test_sm120_sparse_decode_fwd_verify_shapes_t_gt_64_and_sq_gt_1(self):
        sm120_mod = _MODULES["sm120_mod"]
        g = torch.Generator(device="cpu").manual_seed(77)

        swa_cache, swa_ref = _build_v4_cache(2, 64, seed=31)
        extra_cache, extra_ref, _ = _build_v41_fp4_cache(2, 128, seed=41)
        sm_scale = 512 ** (-0.5)

        # Test both (T=72, s_q=1) AND (B=18, s_q=4 -> T=72 > 64) with [B] and [B, s_q] lengths
        for B, s_q, per_token_len in ((72, 1, True), (18, 4, False), (18, 4, True)):
            with self.subTest(B=B, s_q=s_q, per_token_len=per_token_len):
                H = 8
                q = (
                    torch.randn((B, s_q, H, 512), generator=g)
                    .clamp(-1.5, 1.5)
                    .to(torch.bfloat16)
                )
                swa_idx = torch.randint(
                    0, 128, (B, s_q, 16), generator=g, dtype=torch.int32
                )
                ext_idx = torch.randint(
                    0, 256, (B, s_q, 24), generator=g, dtype=torch.int32
                )
                len_shape = (B, s_q) if per_token_len else (B,)
                swa_len = torch.randint(1, 17, len_shape, generator=g, dtype=torch.int32)
                ext_len = torch.randint(1, 25, len_shape, generator=g, dtype=torch.int32)
                sink = torch.linspace(-1.5, 0.5, H, dtype=torch.float32)

                with mock.patch.object(sm120_mod, "_sm120_default_backend", "torch"):
                    got_out, got_lse = sm120_mod.flash_mla_with_kvcache_sm120(
                        q=q,
                        k_cache=swa_cache,
                        indices=swa_idx,
                        topk_length=swa_len,
                        attn_sink=sink,
                        head_dim_v=512,
                        softmax_scale=sm_scale,
                        extra_k_cache=extra_cache,
                        extra_indices_in_kvcache=ext_idx,
                        extra_topk_length=ext_len,
                    )
                ref_out, ref_lse = _math_reference_attention(
                    q,
                    swa_ref,
                    swa_idx,
                    swa_len,
                    extra_ref,
                    ext_idx,
                    ext_len,
                    sink,
                    head_dim_v=512,
                    softmax_scale=sm_scale,
                )
                self.assertEqual(got_out.shape, (B, s_q, H, 512))
                self.assertEqual(got_lse.shape, (B, H, s_q))
                torch.testing.assert_close(
                    got_out.float(), ref_out.float(), atol=1.6e-2, rtol=1.6e-2
                )
                torch.testing.assert_close(got_lse, ref_lse, atol=1e-5, rtol=1e-5)


class TestSM120HybridFlashInferPlusTritonFP4(unittest.TestCase):
    def test_hybrid_flashinfer_swa_plus_triton_v41_fp4_decode_and_prefill(self):
        sm120_mod = _MODULES["sm120_mod"]
        fi_sm120 = importlib.import_module("flashinfer.mla._sparse_mla_sm120")

        # Use pbs=256 SWA cache (production SGLang SWA page_size=256!) and pbs=128 V41_FP4 c2 cache.
        swa_cache, swa_ref = _build_v4_cache(2, 256, seed=55)
        extra_cache, extra_ref, _ = _build_v41_fp4_cache(3, 128, seed=66)

        fi_calls: list[dict[str, object]] = []

        def _fake_flashinfer_paged_attn(
            q2,
            kv_64,
            idx,
            output,
            out_lse,
            softmax_scale,
            *,
            d_v=512,
            topk_length=None,
            attn_sink=None,
            extra_kv_cache=None,
            extra_indices=None,
            extra_topk_length=None,
            mid_out=None,
            mid_lse=None,
        ):
            # In hybrid V41_FP4 mode, FlashInfer MUST receive SWA ONLY with attn_sink=None
            # and explicit d_v == head_dim_v (for both decode T<=64 and prefill T>64).
            self.assertIsNone(extra_kv_cache)
            self.assertIsNone(extra_indices)
            self.assertIsNone(extra_topk_length)
            self.assertIsNone(attn_sink)
            self.assertEqual(kv_64.shape[1], 64)
            self.assertEqual(kv_64.shape[-1], 584)
            fi_calls.append(
                {
                    "num_tokens": q2.shape[0],
                    "d_v": d_v,
                    "has_mid": mid_out is not None,
                    "mid_splits": None if mid_out is None else mid_out.shape[2],
                }
            )

            # Compute exact SWA attention from the split 64-token pages and emit base-2 LSE
            # (`-inf` on empty SWA rows, matching FlashInfer `_api.py:1160`).
            swa_out, swa_lse_e = sm120_mod._sm120_sparse_decode_fwd(
                q2.unsqueeze(1),
                kv_64,
                idx.unsqueeze(1),
                topk_length,
                None,
                head_dim_v=d_v,
                softmax_scale=softmax_scale,
            )
            output.copy_(swa_out.squeeze(1))
            out_lse.copy_(swa_lse_e.squeeze(-1) / math.log(2.0))

        g = torch.Generator(device="cpu").manual_seed(909)
        sm_scale = 512 ** (-0.5)

        cases = [
            # (B, s_q, H, head_dim_v, expect_mid)
            (8, 1, 16, 512, True),  # T=8 <= 64 -> _flash_mla_flashinfer
            (4, 3, 8, 256, True),  # T=12 <= 64, s_q>1, head_dim_v<512
            (80, 1, 16, 512, False),  # T=80 > 64 -> _flash_mla_sm120_prefill
            (16, 5, 8, 256, False),  # T=80 > 64, s_q>1, head_dim_v<512
        ]

        for B, s_q, H, head_dim_v, expect_mid in cases:
            for with_sink in (False, True):
                with self.subTest(
                    B=B, s_q=s_q, H=H, head_dim_v=head_dim_v, with_sink=with_sink
                ):
                    fi_calls.clear()
                    q = (
                        torch.randn((B, s_q, H, 512), generator=g)
                        .clamp(-1.5, 1.5)
                        .to(torch.bfloat16)
                    )
                    swa_idx = torch.randint(
                        0, 512, (B, s_q, 70), generator=g, dtype=torch.int32
                    )
                    ext_idx = torch.randint(
                        0, 384, (B, s_q, 50), generator=g, dtype=torch.int32
                    )
                    swa_len = torch.randint(
                        5, 71, (B, s_q), generator=g, dtype=torch.int32
                    )
                    ext_len = torch.randint(
                        5, 51, (B, s_q), generator=g, dtype=torch.int32
                    )

                    # Exercise edge rows inside the same batch:
                    # - (0, 0): SWA empty, extra valid
                    # - (1, 0): SWA valid, extra empty
                    # - (2, 0): BOTH SWA and extra empty (`lse = -inf`)
                    swa_len[0, 0] = 0
                    ext_len[1, 0] = 0
                    swa_idx[2, 0] = -1
                    ext_idx[2, 0] = -1

                    sink = (
                        torch.linspace(-1.75, 1.25, H, dtype=torch.float32)
                        if with_sink
                        else None
                    )

                    with (
                        mock.patch.object(
                            sm120_mod, "_sm120_default_backend", "flashinfer"
                        ),
                        mock.patch.object(
                            sm120_mod,
                            "_split_kv_pages_to_64",
                            side_effect=_cpu_split_kv_pages_to_64,
                        ),
                        mock.patch.object(
                            fi_sm120,
                            "_sparse_mla_sm120_paged_attention",
                            side_effect=_fake_flashinfer_paged_attn,
                        ),
                        mock.patch.object(
                            sm120_mod,
                            "_run_triton_sparse_v41_fp4",
                            side_effect=_emulate_triton_v41_fp4_on_cpu,
                        ),
                    ):
                        got_out, got_lse = sm120_mod.flash_mla_with_kvcache_sm120(
                            q=q,
                            k_cache=swa_cache,
                            indices=swa_idx,
                            topk_length=swa_len,
                            attn_sink=sink,
                            head_dim_v=head_dim_v,
                            softmax_scale=sm_scale,
                            extra_k_cache=extra_cache,
                            extra_indices_in_kvcache=ext_idx,
                            extra_topk_length=ext_len,
                        )

                    self.assertEqual(len(fi_calls), 1)
                    self.assertEqual(fi_calls[0]["num_tokens"], B * s_q)
                    self.assertEqual(fi_calls[0]["d_v"], head_dim_v)
                    self.assertEqual(fi_calls[0]["has_mid"], expect_mid)
                    if expect_mid:
                        # SWA topk=70 -> ceil(70/64)=2 splits (extra_topk NOT counted!)
                        self.assertEqual(fi_calls[0]["mid_splits"], 2)

                    ref_out, ref_lse = _math_reference_attention(
                        q,
                        swa_ref,
                        swa_idx,
                        swa_len,
                        extra_ref,
                        ext_idx,
                        ext_len,
                        sink,
                        head_dim_v=head_dim_v,
                        softmax_scale=sm_scale,
                    )

                    self.assertEqual(got_out.shape, (B, s_q, H, head_dim_v))
                    self.assertEqual(got_lse.shape, (B, H, s_q))
                    self.assertFalse(bool(torch.isnan(got_out).any()))
                    self.assertFalse(bool(torch.isnan(got_lse).any()))

                    # Empty row (2, 0) checks
                    self.assertTrue(bool((got_out[2, 0] == 0).all()))
                    if sink is None:
                        self.assertTrue(bool(torch.isneginf(got_lse[2, :, 0]).all()))
                    else:
                        torch.testing.assert_close(
                            got_lse[2, :, 0], sink, atol=1e-5, rtol=1e-5
                        )

                    torch.testing.assert_close(
                        got_out.float(), ref_out.float(), atol=2.5e-2, rtol=2.5e-2
                    )
                    finite = torch.isfinite(ref_lse)
                    torch.testing.assert_close(
                        got_lse[finite], ref_lse[finite], atol=1e-4, rtol=1e-4
                    )

    def test_merge_partial_attn_and_apply_attn_sink_nan_safety(self):
        triton_mod = _MODULES["triton_mod"]
        _merge_partial_attn = triton_mod._merge_partial_attn
        _apply_attn_sink = triton_mod._apply_attn_sink

        # Both LSEs == -inf, even with NaN/Inf garbage in uninitialized out buffers!
        B, s_q, H, D = 2, 1, 4, 16
        lse_dead = torch.full((B, s_q, H), float("-inf"), dtype=torch.float32)
        out_garbage1 = torch.full((B, s_q, H, D), float("nan"), dtype=torch.bfloat16)
        out_garbage2 = torch.full((B, s_q, H, D), float("inf"), dtype=torch.bfloat16)

        merged_out, merged_lse = _merge_partial_attn(
            out_garbage1, lse_dead, out_garbage2, lse_dead
        )
        self.assertFalse(bool(torch.isnan(merged_out).any()))
        self.assertFalse(bool(torch.isnan(merged_lse).any()))
        self.assertTrue(bool((merged_out == 0).all()))
        self.assertTrue(bool(torch.isneginf(merged_lse).all()))

        # Applying attn_sink (including -inf sink!) to empty LSE produces 0 out and sink LSE
        sink = torch.tensor([float("-inf"), -2.5, 0.0, 3.0], dtype=torch.float32)
        sunk_out, sunk_lse = _apply_attn_sink(out_garbage1, merged_lse, sink)
        self.assertFalse(bool(torch.isnan(sunk_out).any()))
        self.assertFalse(bool(torch.isnan(sunk_lse).any()))
        self.assertTrue(bool((sunk_out == 0).all()))
        self.assertTrue(bool(torch.isneginf(sunk_lse[:, 0, 0]).all()))
        torch.testing.assert_close(
            sunk_lse[0, 0, 1:], sink[1:], atol=1e-6, rtol=1e-6
        )

    def test_e2m1_bitwise_formula_and_triton_kernel_signature_ast(self):
        ref = _MODULES["ref"]
        codes = torch.arange(16, dtype=torch.uint8)
        got = _e2m1_bitwise_cpu(codes)
        expected = ref.dequantize_e2m1_codes(codes)
        # Bitwise-exact float32 match across all 16 codes (including 0x8 == -0.0)
        self.assertTrue(torch.equal(got.view(torch.int32), expected.view(torch.int32)))

        # Static AST verification of `_tiled_sparse_v41_fp4_kernel` signature vs launch site
        triton_path = (
            _PYTHON_ROOT
            / "sglang"
            / "kernels"
            / "ops"
            / "attention"
            / "flash_mla_sm120_triton.py"
        )
        tree = ast.parse(triton_path.read_text(encoding="utf-8"))
        kernel_params: list[str] | None = None
        launch_pos_count: int | None = None
        launch_kw_names: set[str] = set()

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "_tiled_sparse_v41_fp4_kernel"
            ):
                kernel_params = [arg.arg for arg in node.args.args]
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "_tiled_sparse_v41_fp4_kernel"
            ):
                launch_pos_count = len(node.args)
                launch_kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}

        self.assertIsNotNone(kernel_params)
        self.assertIsNotNone(launch_pos_count)
        assert kernel_params is not None and launch_pos_count is not None
        # `BLOCK_T` is supplied by `@triton.autotune`; all remaining params must be bound.
        autotune_provided = {"BLOCK_T"}
        expected_total = len(kernel_params) - len(autotune_provided)
        self.assertEqual(launch_pos_count + len(launch_kw_names), expected_total)
        self.assertTrue(launch_kw_names.issubset(set(kernel_params)))


if __name__ == "__main__":
    unittest.main()
