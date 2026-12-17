"""CPU unit tests for the opt-in b12x W4A8_MX MoE backend.

Runs purely on CPU with mocked ``b12x`` APIs (no SM120 GPU required).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch.nn import Module, Parameter

REPO_ROOT = Path(__file__).resolve().parents[4]
PYTHON_ROOT = REPO_ROOT / "python"

# E2M1 FP4 magnitude lookup table (indices 0..7 -> positive, 8..15 -> negative).
_FP4_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _dequantize_mxfp4(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1 FP4 ``[..., K//2]`` + E8M0 ``[..., K//32]`` to FP32."""
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    unpacked = torch.stack((_FP4_E2M1_LUT[lo], _FP4_E2M1_LUT[hi]), dim=-1)
    unpacked = unpacked.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    scales = scales.repeat_interleave(32, dim=-1)
    return unpacked * scales


def _reference_swiglu_moe_fp32(
    x: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    swiglu_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 SwiGLU MLP using b12x ``w13_layout='w13'`` (``[up; gate]``).

    Uses deterministic channel-wise sums so zero-padded channels add literal
    ``+0.0`` without BLAS GEMM reduction-tree reordering across N=288 vs N=320.
    """
    w13 = _dequantize_mxfp4(w13_u8, w13_scale_u8)  # [2*N, K]
    w2 = _dequantize_mxfp4(w2_u8, w2_scale_u8)  # [K, N]
    n = w13.shape[0] // 2
    w_up = w13[:n]
    w_gate = w13[n:]
    up = (x.unsqueeze(1) * w_up.unsqueeze(0)).sum(dim=-1)
    gate = (x.unsqueeze(1) * w_gate.unsqueeze(0)).sum(dim=-1)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    act = F.silu(gate) * up
    out = (act.unsqueeze(1) * w2.unsqueeze(0)).sum(dim=-1)
    return act, out


class _MinimalSglangTestEnv:
    """Load real SGLang b12x modules on CPU even when optional server deps are absent."""

    def __init__(self):
        self._saved_modules: dict[str, types.ModuleType | None] = {}
        self._patched_e8m0 = False
        self.resources = SimpleNamespace(buffers={})
        self.platform = SimpleNamespace(is_sm120=True)
        self.fused_funcs: dict[tuple[str, str], object] = {}
        self.choices_mod = None
        self.moe_utils_mod = None
        self.b12x_runner_mod = None
        self.b12x_quant_mod = None

    def _set_module(self, name: str, mod: types.ModuleType) -> None:
        if name not in self._saved_modules:
            self._saved_modules[name] = sys.modules.get(name)
        sys.modules[name] = mod

    def _ensure_pkg(self, name: str, path: Path) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        pkg.__package__ = name
        self._set_module(name, pkg)
        return pkg

    def _load_module_from_file(self, name: str, file_path: Path) -> types.ModuleType:
        if name not in self._saved_modules:
            self._saved_modules[name] = sys.modules.get(name)
        spec = importlib.util.spec_from_file_location(name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def enter(self) -> "_MinimalSglangTestEnv":
        if not hasattr(torch, "float8_e8m0fnu"):
            # PyTorch < 2.7 (e.g. CPU Windows env) lacks float8_e8m0fnu; use a
            # 1-byte dtype placeholder strictly inside this test fixture.
            torch.float8_e8m0fnu = torch.uint8
            self._patched_e8m0 = True

        # Build lightweight namespace packages so importing our target modules
        # does not trigger top-level sglang/__init__.py (which needs pybase64 etc.).
        self._ensure_pkg("sglang", PYTHON_ROOT / "sglang")
        self._ensure_pkg("sglang.srt", PYTHON_ROOT / "sglang" / "srt")
        self._ensure_pkg(
            "sglang.srt.arg_groups", PYTHON_ROOT / "sglang" / "srt" / "arg_groups"
        )
        self._ensure_pkg("sglang.srt.layers", PYTHON_ROOT / "sglang" / "srt" / "layers")
        self._ensure_pkg(
            "sglang.srt.layers.moe", PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe"
        )
        self._ensure_pkg(
            "sglang.srt.layers.moe.moe_runner",
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe" / "moe_runner",
        )
        self._ensure_pkg(
            "sglang.srt.layers.moe.token_dispatcher",
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe" / "token_dispatcher",
        )
        self._ensure_pkg(
            "sglang.srt.layers.quantization",
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "quantization",
        )

        # Stub runtime_context / utils / runner base / standard dispatcher / topk
        # only with the minimal surface our real b12x modules import.
        runtime_ctx = types.ModuleType("sglang.srt.runtime_context")
        runtime_ctx.get_resources = lambda: self.resources
        runtime_ctx.get_platform = lambda: self.platform
        self._set_module("sglang.srt.runtime_context", runtime_ctx)

        srt_utils = types.ModuleType("sglang.srt.utils")
        srt_utils.log_info_on_rank0 = lambda logger, msg, *args, **kwargs: None
        self._set_module("sglang.srt.utils", srt_utils)

        runner_base = types.ModuleType("sglang.srt.layers.moe.moe_runner.base")

        class MoeQuantInfo:
            pass

        class MoeRunnerConfig:
            pass

        def register_fused_func(a2a_name: str, runner_name: str):
            def _decorator(fn):
                self.fused_funcs[(a2a_name, runner_name)] = fn
                return fn

            return _decorator

        runner_base.MoeQuantInfo = MoeQuantInfo
        runner_base.MoeRunnerConfig = MoeRunnerConfig
        runner_base.register_fused_func = register_fused_func
        self._set_module("sglang.srt.layers.moe.moe_runner.base", runner_base)

        standard_mod = types.ModuleType(
            "sglang.srt.layers.moe.token_dispatcher.standard"
        )

        @dataclass
        class StandardCombineInput:
            hidden_states: torch.Tensor

        @dataclass
        class StandardDispatchOutput:
            hidden_states: torch.Tensor
            topk_output: object

        standard_mod.StandardCombineInput = StandardCombineInput
        standard_mod.StandardDispatchOutput = StandardDispatchOutput
        self._set_module(
            "sglang.srt.layers.moe.token_dispatcher.standard", standard_mod
        )

        topk_mod = types.ModuleType("sglang.srt.layers.moe.topk")

        class TopKOutputChecker:
            @staticmethod
            def format_is_bypassed(topk_output) -> bool:
                return bool(getattr(topk_output, "is_bypassed", False))

        topk_mod.TopKOutputChecker = TopKOutputChecker
        self._set_module("sglang.srt.layers.moe.topk", topk_mod)

        # Load real choices.py
        self.choices_mod = self._load_module_from_file(
            "sglang.srt.arg_groups.choices",
            PYTHON_ROOT / "sglang" / "srt" / "arg_groups" / "choices.py",
        )

        # Load real b12x runner & quant method
        self.b12x_runner_mod = self._load_module_from_file(
            "sglang.srt.layers.moe.moe_runner.b12x",
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe" / "moe_runner" / "b12x.py",
        )
        self.b12x_quant_mod = self._load_module_from_file(
            "sglang.srt.layers.quantization.mxfp4_b12x_moe",
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "quantization" / "mxfp4_b12x_moe.py",
        )
        return self

    def exit(self) -> None:
        if self.b12x_runner_mod is not None:
            self.b12x_runner_mod.clear_b12x_caches()
        for name, prev in self._saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        if self._patched_e8m0 and hasattr(torch, "float8_e8m0fnu"):
            delattr(torch, "float8_e8m0fnu")


def _extract_moe_runner_backend_enum():
    """Execute MoeRunnerBackend + _MoeRunnerBackendPredicates directly from utils.py."""
    utils_path = PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe" / "utils.py"
    source = utils_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in ("_MoeRunnerBackendPredicates", "MoeRunnerBackend")
    ]
    assert len(selected) == 2
    ns = {"Enum": __import__("enum").Enum}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(utils_path), "exec"), ns)
    return ns["MoeRunnerBackend"]


@dataclass(frozen=True)
class _FakeWeightPlan:
    quant_modes: str
    source_format: str
    activation: str
    params_dtype: torch.dtype
    num_experts: int
    hidden_size: int
    intermediate_size: int
    w13_layout: str


@dataclass(frozen=True)
class _FakeBinding:
    scratch: torch.Tensor
    a: torch.Tensor
    experts: object
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    output: torch.Tensor
    input_scales_static: bool
    compact_launches: object = None


class _FakeScratchPlan:
    def __init__(self, caps, launch_plan, total_nbytes: int, bind_log: list):
        self.caps = caps
        self.launch_plan = launch_plan
        self.layout = SimpleNamespace(total_nbytes=total_nbytes)
        self._bind_log = bind_log

    def bind(
        self,
        *,
        scratch,
        a,
        experts,
        topk_weights,
        topk_ids,
        output=None,
        input_scales_static=False,
    ):
        self._bind_log.append(
            {
                "scratch": scratch,
                "a": a,
                "experts": experts,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "output": output,
                "output_all_zero_at_bind": bool(
                    output is not None and torch.all(output == 0).item()
                ),
                "input_scales_static": input_scales_static,
            }
        )
        return _FakeBinding(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            input_scales_static=input_scales_static,
            compact_launches=None,
        )


def _make_fake_b12x_api(
    *,
    implementation: str = "micro",
    max_tokens_per_launch: int | None = None,
    bytes_per_token: int = 1024,
    with_compact_launches: bool = True,
    add_one_on_run: bool = False,
):
    """Build a realistic mock ``b12x.moe.fused_moe.api`` module."""
    mod = types.ModuleType("b12x.moe.fused_moe.api")
    mod.plan_weights_calls = []
    mod.prepare_weights_calls = []
    mod.caps_calls = []
    mod.plan_calls = []
    mod.bind_log = []
    mod.run_calls = []
    mod.compact_calls = []
    mod.compact_sentinel = object()

    def plan_weights(**kwargs):
        mod.plan_weights_calls.append(dict(kwargs))
        return _FakeWeightPlan(
            quant_modes=kwargs["quant_modes"],
            source_format=kwargs["source_format"],
            activation=kwargs["activation"],
            params_dtype=kwargs["params_dtype"],
            num_experts=kwargs["num_experts"],
            hidden_size=kwargs["hidden_size"],
            intermediate_size=kwargs["intermediate_size"],
            w13_layout=kwargs["w13_layout"],
        )

    def prepare_weights(**kwargs):
        mod.prepare_weights_calls.append(dict(kwargs))
        return SimpleNamespace(
            plan=kwargs["plan"],
            n64_repack=(kwargs["plan"].intermediate_size % 128 == 64),
            w1_fp4=kwargs["w1_fp4"],
            w2_fp4=kwargs["w2_fp4"],
        )

    class Caps:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            mod.caps_calls.append(dict(kwargs))

    def plan(caps):
        mod.plan_calls.append(caps)
        limit = (
            caps.max_tokens
            if max_tokens_per_launch is None
            else max_tokens_per_launch
        )
        launch_plan = SimpleNamespace(
            implementation=implementation,
            quant_mode=caps.quant_mode,
            n=caps.weight_plan.intermediate_size,
            max_tokens_per_launch=limit,
        )
        total_nbytes = int(caps.max_tokens) * bytes_per_token
        return _FakeScratchPlan(caps, launch_plan, total_nbytes, mod.bind_log)

    def run(*, binding):
        mod.run_calls.append(binding)
        if add_one_on_run:
            # Simulates w4a8_phase2 atomic scatter_add into zero-initialized output.
            binding.output.add_(binding.a + 1.0)
        return binding.output

    mod.plan_weights = plan_weights
    mod.prepare_weights = prepare_weights
    mod.Caps = Caps
    mod.plan = plan
    mod.run = run
    if with_compact_launches:

        def _compact_launches(launch_plan, caps):
            mod.compact_calls.append((launch_plan, caps))
            return mod.compact_sentinel

        mod._compact_launches = _compact_launches
    return mod


class TestMxfp4B12xMoe(unittest.TestCase):
    def setUp(self):
        self.env = _MinimalSglangTestEnv().enter()
        self.b12x_runner = self.env.b12x_runner_mod
        self.b12x_quant = self.env.b12x_quant_mod

    def tearDown(self):
        self.env.exit()

    def test_pad_intermediate_size_to_64_and_swiglu_identity(self):
        torch.manual_seed(42)
        E, K, N = 2, 256, 288

        orig_w13 = torch.randint(0, 256, (E, 2 * N, K // 2), dtype=torch.uint8)
        orig_w13_s = torch.randint(124, 131, (E, 2 * N, K // 32), dtype=torch.uint8)
        orig_w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
        orig_w2_s = torch.randint(124, 131, (E, K, N // 32), dtype=torch.uint8)

        layer = Module()
        layer.w13_weight = Parameter(orig_w13.clone(), requires_grad=False)
        layer.w13_weight_scale_inv = Parameter(
            orig_w13_s.clone().view(torch.float8_e8m0fnu), requires_grad=False
        )
        layer.w2_weight = Parameter(orig_w2.clone(), requires_grad=False)
        layer.w2_weight_scale_inv = Parameter(
            orig_w2_s.clone().view(torch.float8_e8m0fnu), requires_grad=False
        )
        layer.intermediate_size_per_partition = N
        moe_cfg = SimpleNamespace(intermediate_size_per_partition=N)

        did_pad = self.b12x_quant._pad_intermediate_size_to_64(layer, moe_cfg)
        self.assertTrue(did_pad)
        self.assertEqual(layer.intermediate_size_per_partition, 320)
        self.assertEqual(moe_cfg.intermediate_size_per_partition, 320)

        w13_pad = layer.w13_weight.data.view(torch.uint8)
        w13_s_pad = layer.w13_weight_scale_inv.data.view(torch.uint8)
        w2_pad = layer.w2_weight.data.view(torch.uint8)
        w2_s_pad = layer.w2_weight_scale_inv.data.view(torch.uint8)

        self.assertEqual(tuple(w13_pad.shape), (E, 640, K // 2))
        self.assertEqual(tuple(w13_s_pad.shape), (E, 640, K // 32))
        self.assertEqual(tuple(w2_pad.shape), (E, K, 160))
        self.assertEqual(tuple(w2_s_pad.shape), (E, K, 10))

        # Check [up; gate] preservation + 0 weight / 127 (1.0) E8M0 scale fill
        self.assertTrue(torch.equal(w13_pad[:, :288], orig_w13[:, :288]))
        self.assertTrue(torch.all(w13_pad[:, 288:320] == 0))
        self.assertTrue(torch.equal(w13_pad[:, 320:608], orig_w13[:, 288:]))
        self.assertTrue(torch.all(w13_pad[:, 608:640] == 0))

        self.assertTrue(torch.equal(w13_s_pad[:, :288], orig_w13_s[:, :288]))
        self.assertTrue(torch.all(w13_s_pad[:, 288:320] == 127))
        self.assertTrue(torch.equal(w13_s_pad[:, 320:608], orig_w13_s[:, 288:]))
        self.assertTrue(torch.all(w13_s_pad[:, 608:640] == 127))

        self.assertTrue(torch.equal(w2_pad[:, :, :144], orig_w2))
        self.assertTrue(torch.all(w2_pad[:, :, 144:] == 0))
        self.assertTrue(torch.equal(w2_s_pad[:, :, :9], orig_w2_s))
        self.assertTrue(torch.all(w2_s_pad[:, :, 9:] == 127))

        # Already-aligned 320 is a no-op
        self.assertFalse(self.b12x_quant._pad_intermediate_size_to_64(layer, moe_cfg))

        # Bit-exact FP32 SwiGLU identity between [288] and [320] (both unclamped & clamped)
        x = torch.randn(4, K, dtype=torch.float32)
        for swiglu_limit in (None, 7.0):
            for e in range(E):
                act_288, out_288 = _reference_swiglu_moe_fp32(
                    x,
                    orig_w13[e],
                    orig_w13_s[e],
                    orig_w2[e],
                    orig_w2_s[e],
                    swiglu_limit=swiglu_limit,
                )
                act_320, out_320 = _reference_swiglu_moe_fp32(
                    x,
                    w13_pad[e],
                    w13_s_pad[e],
                    w2_pad[e],
                    w2_s_pad[e],
                    swiglu_limit=swiglu_limit,
                )
                self.assertTrue(torch.equal(act_320[:, :288], act_288))
                self.assertTrue(torch.all(act_320[:, 288:] == 0.0))
                self.assertTrue(
                    torch.equal(out_320, out_288),
                    f"Expected bit-exact SwiGLU identity for expert {e}, limit={swiglu_limit}",
                )

    def test_config_validation_rejects_unsupported_and_accepts_swiglu_limit(self):
        fake_api = _make_fake_b12x_api()
        MoeRunnerBackend = _extract_moe_runner_backend_enum()

        fake_runner_mod = types.ModuleType("sglang.srt.layers.moe.moe_runner.runner")
        created_runners = []

        class FakeMoeRunner:
            def __init__(self, backend, cfg):
                self.runner_backend = backend
                self.config = cfg
                created_runners.append((backend, cfg))

        fake_runner_mod.MoeRunner = FakeMoeRunner
        fake_utils_mod = types.ModuleType("sglang.srt.layers.moe.utils")
        fake_utils_mod.MoeRunnerBackend = MoeRunnerBackend

        with mock.patch.dict(
            sys.modules,
            {
                "b12x.moe.fused_moe.api": fake_api,
                "sglang.srt.layers.moe.moe_runner.runner": fake_runner_mod,
                "sglang.srt.layers.moe.utils": fake_utils_mod,
            },
        ):
            fp8_stub = SimpleNamespace(create_weights=mock.MagicMock())
            method = self.b12x_quant.Mxfp4B12xMoEMethod(fp8_stub, prefix="layer.0")
            self.assertTrue(method.fuse_routed_scaling_factor_in_topk)
            self.assertTrue(method.load_up_proj_weight_first)

            # create_weights alignment validation (hidden_size % 256 == 0, intermediate % 32 == 0)
            dummy_layer = Module()
            with self.assertRaises(ValueError):
                method.create_weights(dummy_layer, 2, 128, 288, torch.bfloat16)
            with self.assertRaises(ValueError):
                method.create_weights(dummy_layer, 2, 192, 288, torch.bfloat16)
            with self.assertRaises(ValueError):
                method.create_weights(dummy_layer, 2, 256, 300, torch.bfloat16)
            method.create_weights(dummy_layer, 2, 256, 288, torch.bfloat16)
            fp8_stub.create_weights.assert_called_once()
            self.assertEqual(
                fp8_stub.create_weights.call_args.kwargs["fp4_scale_dtype"],
                torch.float8_e8m0fnu,
            )

            dummy_layer.w13_weight = Parameter(
                torch.zeros((2, 576, 128), dtype=torch.uint8), requires_grad=False
            )

            # Reject non-SiLU, non-gated, Bailing post-SiLU gemm1_clamp_limit, alpha, beta, router_on_input
            bad_configs = [
                SimpleNamespace(activation="gelu", is_gated=True),
                SimpleNamespace(activation="silu", is_gated=False),
                SimpleNamespace(
                    activation="silu", is_gated=True, gemm1_clamp_limit=7.0
                ),
                SimpleNamespace(activation="silu", is_gated=True, gemm1_alpha=1.702),
                SimpleNamespace(activation="silu", is_gated=True, gemm1_beta=1.0),
                SimpleNamespace(
                    activation="silu",
                    is_gated=True,
                    apply_router_weight_on_input=True,
                ),
            ]
            for cfg in bad_configs:
                with self.assertRaises(ValueError, msg=f"Should reject {cfg}"):
                    method.create_moe_runner(dummy_layer, cfg)

            # Accept valid gated SiLU with scalar swiglu_limit
            good_cfg = SimpleNamespace(
                activation="silu",
                is_gated=True,
                swiglu_limit=7.0,
                gemm1_clamp_limit=None,
                gemm1_alpha=None,
                gemm1_beta=None,
                apply_router_weight_on_input=False,
                layer=None,
            )
            method.create_moe_runner(dummy_layer, good_cfg)
            self.assertEqual(method._swiglu_limit, 7.0)
            self.assertIs(good_cfg.layer, dummy_layer)
            self.assertEqual(
                method.get_moe_runner_backend(dummy_layer), MoeRunnerBackend.B12X
            )
            self.assertEqual(len(created_runners), 1)
            self.assertEqual(created_runners[0][0], MoeRunnerBackend.B12X)

    def test_backend_enum_choices_and_fp8_fallback_wiring(self):
        # 1. CLI choices include "b12x"
        self.assertIn("b12x", self.env.choices_mod.MOE_RUNNER_BACKEND_CHOICES)

        # 2. MoeRunnerBackend enum and predicates
        MoeRunnerBackend = _extract_moe_runner_backend_enum()
        self.assertEqual(MoeRunnerBackend.B12X.value, "b12x")
        self.assertTrue(MoeRunnerBackend.B12X.is_b12x())
        self.assertFalse(MoeRunnerBackend.HUMMING.is_b12x())
        self.assertFalse(MoeRunnerBackend.FLASHINFER_MXFP4.is_b12x())

        # 3. StandardDispatcher._keeps_global_expert_ids MUST NOT include is_b12x()
        std_src = (
            PYTHON_ROOT
            / "sglang"
            / "srt"
            / "layers"
            / "moe"
            / "token_dispatcher"
            / "standard.py"
        ).read_text(encoding="utf-8")
        std_tree = ast.parse(std_src)
        keeps_fn = next(
            n
            for n in ast.walk(std_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_keeps_global_expert_ids"
        )
        self.assertNotIn("is_b12x", ast.unparse(keeps_fn))

        # 4. runner.py wires elif runner_backend.is_b12x(): with runner_core = None
        runner_src = (
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "moe" / "moe_runner" / "runner.py"
        ).read_text(encoding="utf-8")
        self.assertIn("elif runner_backend.is_b12x():", runner_src)
        self.assertIn("from sglang.srt.layers.moe.moe_runner import b12x", runner_src)

        # 5. fp8.py dispatches FP4 experts to Mxfp4B12xMoEMethod and executes real
        #    Fp8MoEMethod._resolve_moe_runner_backend fallback -> TRITON for non-FP4 FP8 MoE
        fp8_src = (
            PYTHON_ROOT / "sglang" / "srt" / "layers" / "quantization" / "fp8.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "if self.is_fp4_experts and get_moe_runner_backend().is_b12x():", fp8_src
        )
        self.assertIn("return Mxfp4B12xMoEMethod(fp8_method, prefix=prefix)", fp8_src)

        fp8_tree = ast.parse(fp8_src)
        fp8_moe_cls = next(
            n
            for n in fp8_tree.body
            if isinstance(n, ast.ClassDef) and n.name == "Fp8MoEMethod"
        )
        resolve_fn = next(
            n
            for n in fp8_moe_cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_resolve_moe_runner_backend"
        )
        ns = {
            "MoeRunnerBackend": MoeRunnerBackend,
            "get_moe_runner_backend": lambda: MoeRunnerBackend.B12X,
            "_is_hip": False,
            "_use_aiter": False,
            "_use_hip_int4": False,
        }
        exec(
            compile(ast.Module(body=[resolve_fn], type_ignores=[]), "fp8.py", "exec"),
            ns,
        )
        dummy_fp8 = SimpleNamespace(is_deepgemm_moe_runner_backend_enabled=lambda: False)
        self.assertEqual(
            ns["_resolve_moe_runner_backend"](dummy_fp8), MoeRunnerBackend.TRITON
        )

        # Also ensure auto / humming defaults are unchanged in fp8._resolve_moe_runner_backend
        ns["get_moe_runner_backend"] = lambda: MoeRunnerBackend.AUTO
        self.assertEqual(
            ns["_resolve_moe_runner_backend"](dummy_fp8), MoeRunnerBackend.TRITON
        )
        ns["get_moe_runner_backend"] = lambda: MoeRunnerBackend.HUMMING
        self.assertEqual(
            ns["_resolve_moe_runner_backend"](dummy_fp8), MoeRunnerBackend.HUMMING
        )

    def test_b12x_import_helper_standalone_vendored_and_missing(self):
        fake_standalone = _make_fake_b12x_api()
        fake_vendored = _make_fake_b12x_api()

        # 1. Standalone b12x.moe.fused_moe.api
        with mock.patch.dict(
            sys.modules, {"b12x.moe.fused_moe.api": fake_standalone}
        ):
            self.assertTrue(self.b12x_runner.is_b12x_available())
            self.assertIs(
                self.b12x_runner._import_b12x_fused_moe_api(), fake_standalone
            )

        # 2. Vendored fallback when standalone b12x is absent
        compat_sentinel = types.ModuleType("flashinfer.experimental.b12x._compat.b12x")
        compat_imported = []

        def fake_import_module(name, package=None):
            if name == "b12x.moe.fused_moe.api":
                raise ModuleNotFoundError("No module named 'b12x'")
            if name == "flashinfer.experimental.b12x._compat.b12x":
                compat_imported.append(name)
                return compat_sentinel
            if name == "flashinfer.experimental.b12x.moe.fused_moe.api":
                return fake_vendored
            raise ModuleNotFoundError(name)

        with mock.patch.object(
            self.b12x_runner.importlib, "import_module", side_effect=fake_import_module
        ):
            with mock.patch.dict(sys.modules, {}, clear=False):
                sys.modules.pop("b12x", None)
                self.assertTrue(self.b12x_runner.is_b12x_available())
                self.assertIs(
                    self.b12x_runner._import_b12x_fused_moe_api(), fake_vendored
                )
                self.assertGreaterEqual(len(compat_imported), 1)
                sys.modules.pop("b12x", None)

        # 3. Neither installed -> is_b12x_available() False & clear RuntimeError
        def always_missing(name, package=None):
            raise ModuleNotFoundError(f"No module named {name!r}")

        with mock.patch.object(
            self.b12x_runner.importlib, "import_module", side_effect=always_missing
        ):
            self.assertFalse(self.b12x_runner.is_b12x_available())
            with self.assertRaises(RuntimeError) as ctx:
                self.b12x_runner._import_b12x_fused_moe_api()
            self.assertIn("flashinfer.experimental.b12x", str(ctx.exception))
            with self.assertRaises(RuntimeError):
                self.b12x_quant.Mxfp4B12xMoEMethod(SimpleNamespace(), prefix="layer.0")

    def test_mocked_b12x_prepare_micro_chunking_and_scratch_reuse(self):
        # Verify fused func registered under ("none", "b12x")
        self.assertIn(("none", "b12x"), self.env.fused_funcs)
        fused_fn = self.env.fused_funcs[("none", "b12x")]

        # --- Part A: process_weights_after_loading contract ---
        fake_api = _make_fake_b12x_api(
            implementation="micro",
            bytes_per_token=1024,
            with_compact_launches=True,
            add_one_on_run=True,
        )
        E, K, N = 2, 256, 288

        layer = Module()
        # Simulate Fp8MoEMethod.process_weights_after_loading converting fp4 bytes to int8
        layer.w13_weight = Parameter(
            torch.randint(-128, 127, (E, 2 * N, K // 2), dtype=torch.int8),
            requires_grad=False,
        )
        layer.w13_weight_scale_inv = Parameter(
            torch.full((E, 2 * N, K // 32), 127, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            ),
            requires_grad=False,
        )
        layer.w2_weight = Parameter(
            torch.randint(-128, 127, (E, K, N // 2), dtype=torch.int8),
            requires_grad=False,
        )
        layer.w2_weight_scale_inv = Parameter(
            torch.full((E, K, N // 32), 127, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            ),
            requires_grad=False,
        )
        layer.intermediate_size_per_partition = N

        fp8_stub = SimpleNamespace(process_weights_after_loading=mock.MagicMock())
        with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe.api": fake_api}):
            method = self.b12x_quant.Mxfp4B12xMoEMethod(fp8_stub, prefix="model.layers.3")
            method._swiglu_limit = 7.0
            method._params_dtype = torch.bfloat16
            method.moe_runner_config = SimpleNamespace(
                intermediate_size_per_partition=N
            )
            method.process_weights_after_loading(layer)

        fp8_stub.process_weights_after_loading.assert_called_once_with(layer)
        self.assertEqual(layer._dsv4_mxfp4_backend, "b12x")
        self.assertEqual(layer._b12x_swiglu_limit, 7.0)
        self.assertEqual(layer.intermediate_size_per_partition, 320)
        # Raw attributes freed after preparation
        for attr in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            self.assertFalse(hasattr(layer, attr))

        self.assertEqual(len(fake_api.plan_weights_calls), 1)
        pw = fake_api.plan_weights_calls[0]
        self.assertEqual(pw["quant_modes"], "w4a8_mx")
        self.assertEqual(pw["source_format"], "fp4_e8m0_k32")
        self.assertEqual(pw["activation"], "silu")
        self.assertEqual(pw["params_dtype"], torch.bfloat16)
        self.assertEqual(pw["num_experts"], E)
        self.assertEqual(pw["hidden_size"], K)
        self.assertEqual(pw["intermediate_size"], 320)
        self.assertEqual(pw["w13_layout"], "w13")

        self.assertEqual(len(fake_api.prepare_weights_calls), 1)
        prep = fake_api.prepare_weights_calls[0]
        self.assertEqual(prep["w1_fp4"].dtype, torch.uint8)
        self.assertEqual(prep["w2_fp4"].dtype, torch.uint8)
        self.assertEqual(prep["w1_blockscale"].dtype, torch.uint8)
        self.assertEqual(prep["w2_blockscale"].dtype, torch.uint8)
        self.assertEqual(tuple(prep["w1_fp4"].shape), (E, 640, K // 2))
        self.assertEqual(tuple(prep["w2_fp4"].shape), (E, K, 160))
        self.assertTrue(torch.equal(prep["w1_global_scale"], torch.ones(E)))
        self.assertTrue(torch.equal(prep["a1_gscale"], torch.ones(E)))
        self.assertTrue(torch.equal(prep["w2_global_scale"], torch.ones(E)))
        self.assertTrue(torch.equal(prep["a2_gscale"], torch.ones(E)))

        quant_info = self.b12x_runner.B12xMxfp4MoeQuantInfo(
            prepared_experts=layer._b12x_prepared_experts,
            weight_plan=layer._b12x_weight_plan,
            swiglu_limit=layer._b12x_swiglu_limit,
            params_dtype=layer._b12x_params_dtype,
        )
        std_mod = sys.modules["sglang.srt.layers.moe.token_dispatcher.standard"]
        runner_cfg = SimpleNamespace()

        # --- Part B: 0-token guard ---
        with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe.api": fake_api}):
            x_empty = torch.empty((0, K), dtype=torch.bfloat16)
            topk_empty = SimpleNamespace(
                topk_weights=torch.empty((0, 2), dtype=torch.float32),
                topk_ids=torch.empty((0, 2), dtype=torch.int32),
            )
            out_empty = fused_fn(
                std_mod.StandardDispatchOutput(x_empty, topk_empty),
                quant_info,
                runner_cfg,
            )
            self.assertIs(out_empty.hidden_states, x_empty)
            self.assertEqual(len(fake_api.plan_calls), 0)
            self.assertEqual(len(fake_api.run_calls), 0)

        # --- Part C: N64 micro decode (m=3 -> bucket=4), zero-init output,
        #             compact_launches, inference_mode scratch, plan cache reuse ---
        with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe.api": fake_api}):
            x_noncontig = torch.randn(K, 3, dtype=torch.bfloat16).t()
            self.assertFalse(x_noncontig.is_contiguous())
            topk_out = SimpleNamespace(
                topk_weights=torch.full((3, 2), 0.5, dtype=torch.float16),
                topk_ids=torch.tensor([[0, 1], [1, -1], [0, 1]], dtype=torch.int64),
            )
            with torch.inference_mode():
                res = fused_fn(
                    std_mod.StandardDispatchOutput(x_noncontig, topk_out),
                    quant_info,
                    runner_cfg,
                )

            self.assertTrue(
                torch.equal(res.hidden_states, x_noncontig.contiguous() + 1.0)
            )
            self.assertEqual(len(fake_api.caps_calls), 1)
            caps_kw = fake_api.caps_calls[0]
            self.assertEqual(caps_kw["max_tokens"], 4)
            self.assertEqual(caps_kw["num_topk"], 2)
            self.assertEqual(caps_kw["quant_mode"], "w4a8_mx")
            self.assertEqual(caps_kw["route_num_experts"], 0)
            self.assertEqual(caps_kw["swiglu_limit"], 7.0)

            self.assertEqual(len(fake_api.bind_log), 1)
            b_rec = fake_api.bind_log[0]
            self.assertTrue(b_rec["output_all_zero_at_bind"])
            self.assertTrue(b_rec["input_scales_static"])
            self.assertTrue(b_rec["a"].is_contiguous())
            self.assertEqual(b_rec["topk_weights"].dtype, torch.float32)
            self.assertEqual(b_rec["topk_ids"].dtype, torch.int32)
            self.assertEqual(len(fake_api.run_calls), 1)
            self.assertIs(
                fake_api.run_calls[0].compact_launches, fake_api.compact_sentinel
            )

            # Shared scratch stored in get_resources().buffers, non-inference, uint8
            buf_key = "b12x_moe_scratch:cpu"
            self.assertIn(buf_key, self.env.resources.buffers)
            buf1 = self.env.resources.buffers[buf_key]
            self.assertEqual(buf1.dtype, torch.uint8)
            self.assertEqual(buf1.numel(), 4096)
            self.assertFalse(buf1.is_inference())
            ptr1 = buf1.data_ptr()

            # Second call with m=4 hits the same bucket=4 cache & reuses buffer!
            x4 = torch.randn(4, K, dtype=torch.bfloat16)
            topk4 = SimpleNamespace(
                topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            )
            res4 = fused_fn(
                std_mod.StandardDispatchOutput(x4, topk4), quant_info, runner_cfg
            )
            self.assertTrue(torch.equal(res4.hidden_states, x4 + 1.0))
            self.assertEqual(len(fake_api.plan_calls), 1)
            self.assertEqual(self.env.resources.buffers[buf_key].data_ptr(), ptr1)

        # --- Part D: Dynamic max_tokens_per_launch chunking & grow-only scratch ---
        self.b12x_runner.clear_b12x_caches()
        fake_dyn = _make_fake_b12x_api(
            implementation="dynamic",
            max_tokens_per_launch=4,
            bytes_per_token=2048,
            with_compact_launches=False,
            add_one_on_run=True,
        )
        with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe.api": fake_dyn}):
            x10 = torch.randn(10, K, dtype=torch.bfloat16)
            topk10 = SimpleNamespace(
                topk_weights=torch.full((10, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((10, 2), dtype=torch.int32),
            )
            res10 = fused_fn(
                std_mod.StandardDispatchOutput(x10, topk10), quant_info, runner_cfg
            )
            self.assertTrue(torch.equal(res10.hidden_states, x10 + 1.0))
            # 10 tokens split into 4 + 4 + 2 launches!
            self.assertEqual([b.a.shape[0] for b in fake_dyn.run_calls], [4, 4, 2])
            self.assertTrue(
                all(rec["output_all_zero_at_bind"] for rec in fake_dyn.bind_log)
            )
            self.assertTrue(
                all(rec["a"].is_contiguous() for rec in fake_dyn.bind_log)
            )
            self.assertTrue(
                all(rec["output"].is_contiguous() for rec in fake_dyn.bind_log)
            )

            # Buffer grew from 4096 -> 8192 (4 * 2048)
            buf_grown = self.env.resources.buffers["b12x_moe_scratch:cpu"]
            self.assertEqual(buf_grown.numel(), 8192)
            grown_ptr = buf_grown.data_ptr()

            # Follow-up smaller batch (m=2 -> needs 4096 bytes) reuses grown buffer!
            x2 = torch.randn(2, K, dtype=torch.bfloat16)
            topk2 = SimpleNamespace(
                topk_weights=torch.full((2, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((2, 2), dtype=torch.int32),
            )
            res2 = fused_fn(
                std_mod.StandardDispatchOutput(x2, topk2), quant_info, runner_cfg
            )
            self.assertTrue(torch.equal(res2.hidden_states, x2 + 1.0))
            self.assertEqual(
                self.env.resources.buffers["b12x_moe_scratch:cpu"].data_ptr(), grown_ptr
            )
            self.assertEqual(fake_dyn.bind_log[-1]["scratch"].numel(), 4096)

    def test_cuda_graph_capture_isolates_scratch_from_eager_buffer(self):
        # 1. Verify _is_stream_capturing checks torch.cuda.device + is_current_stream_capturing
        self.assertFalse(self.b12x_runner._is_stream_capturing(torch.device("cpu")))

        entered_devices = []

        class _FakeCudaDeviceCtx:
            def __init__(self, dev):
                self._dev = dev

            def __enter__(self):
                entered_devices.append(self._dev)
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        cuda_dev = torch.device("cuda", 0)
        with (
            mock.patch.object(torch.cuda, "device", side_effect=_FakeCudaDeviceCtx),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
        ):
            self.assertTrue(self.b12x_runner._is_stream_capturing(cuda_dev))
        self.assertEqual(entered_devices, [cuda_dev])

        with (
            mock.patch.object(torch.cuda, "device", side_effect=_FakeCudaDeviceCtx),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
        ):
            self.assertFalse(self.b12x_runner._is_stream_capturing(cuda_dev))

        # 2. Simulate full lifecycle:
        #    (a) cold capture -> must NOT populate get_resources().buffers
        #    (b) eager warmup (m=8) -> allocates buffers["b12x_moe_scratch:cpu"]
        #    (c) stream capture (m=8) -> must NOT bind or overwrite shared eager buffer
        #    (d) eager prefill (m=256) -> grows shared buffer without aliasing captured scratch
        fused_fn = self.env.fused_funcs[("none", "b12x")]
        std_mod = sys.modules["sglang.srt.layers.moe.token_dispatcher.standard"]
        E, K, N = 2, 256, 320
        weight_plan = _FakeWeightPlan(
            quant_modes="w4a8_mx",
            source_format="fp4_e8m0_k32",
            activation="silu",
            params_dtype=torch.bfloat16,
            num_experts=E,
            hidden_size=K,
            intermediate_size=N,
            w13_layout="w13",
        )
        quant_info = self.b12x_runner.B12xMxfp4MoeQuantInfo(
            prepared_experts=SimpleNamespace(plan=weight_plan, n64_repack=True),
            weight_plan=weight_plan,
            swiglu_limit=None,
            params_dtype=torch.bfloat16,
        )
        runner_cfg = SimpleNamespace()
        fake_api = _make_fake_b12x_api(
            implementation="micro",
            bytes_per_token=1024,
            with_compact_launches=True,
            add_one_on_run=True,
        )
        buf_key = "b12x_moe_scratch:cpu"

        def _run_batch(m: int):
            x = torch.randn(m, K, dtype=torch.bfloat16)
            topk = SimpleNamespace(
                topk_weights=torch.full((m, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((m, 2), dtype=torch.int32),
            )
            return fused_fn(
                std_mod.StandardDispatchOutput(x, topk), quant_info, runner_cfg
            )

        with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe.api": fake_api}):
            # (a) Cold stream capture does not leak graph scratch into buffers
            with mock.patch.object(
                self.b12x_runner, "_is_stream_capturing", return_value=True
            ):
                with torch.inference_mode():
                    _run_batch(8)
            self.assertNotIn(buf_key, self.env.resources.buffers)
            cold_capture_scratch = fake_api.bind_log[-1]["scratch"]
            self.assertEqual(cold_capture_scratch.numel(), 8 * 1024)
            self.assertFalse(cold_capture_scratch.is_inference())

            # (b) Eager warmup (m=8) populates shared buffer
            with mock.patch.object(
                self.b12x_runner, "_is_stream_capturing", return_value=False
            ):
                _run_batch(8)
            self.assertIn(buf_key, self.env.resources.buffers)
            warmup_buf = self.env.resources.buffers[buf_key]
            self.assertEqual(warmup_buf.numel(), 8 * 1024)
            self.assertEqual(
                fake_api.bind_log[-1]["scratch"].data_ptr(), warmup_buf.data_ptr()
            )

            # (c) Stream capture (m=8) allocates isolated scratch, leaving warmup_buf untouched
            with mock.patch.object(
                self.b12x_runner, "_is_stream_capturing", return_value=True
            ):
                with torch.inference_mode():
                    _run_batch(8)
            captured_scratch = fake_api.bind_log[-1]["scratch"]
            self.assertEqual(captured_scratch.numel(), 8 * 1024)
            self.assertFalse(captured_scratch.is_inference())
            self.assertNotEqual(captured_scratch.data_ptr(), warmup_buf.data_ptr())
            self.assertIs(self.env.resources.buffers[buf_key], warmup_buf)
            captured_scratch.fill_(0x5A)

            # (d) Eager prefill (m=256) grows buffers[buf_key] without aliasing/corrupting captured_scratch
            with mock.patch.object(
                self.b12x_runner, "_is_stream_capturing", return_value=False
            ):
                _run_batch(256)
            prefill_buf = self.env.resources.buffers[buf_key]
            self.assertEqual(prefill_buf.numel(), 256 * 1024)
            self.assertNotEqual(prefill_buf.data_ptr(), warmup_buf.data_ptr())
            self.assertNotEqual(prefill_buf.data_ptr(), captured_scratch.data_ptr())
            self.assertEqual(
                fake_api.bind_log[-1]["scratch"].data_ptr(), prefill_buf.data_ptr()
            )
            prefill_buf.fill_(0xAA)
            self.assertTrue(torch.all(captured_scratch == 0x5A))


if __name__ == "__main__":
    unittest.main()
