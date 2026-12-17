# Branch 2: `b12x` W4A8_MX MoE Backend Hand-off (`perf/rtx6000d-v41-b12x-moe`)

## Completed

1. **Opt-in `--moe-runner-backend b12x` Wiring** (zero change to `auto` / `humming` / `flashinfer_mxfp4` defaults or `STAGE=prod`):
   - Added `"b12x"` to `MOE_RUNNER_BACKEND_CHOICES` (`python/sglang/srt/arg_groups/choices.py`) and `MoeRunnerBackend.B12X` + `is_b12x()` (`python/sglang/srt/layers/moe/utils.py`).
   - Wired `MoeRunner.__init__` (`python/sglang/srt/layers/moe/moe_runner/runner.py`) for the fused `b12x` path (rejecting LoRA cleanly).
   - Wired `Fp8Config.get_quant_method` (`python/sglang/srt/layers/quantization/fp8.py`) to dispatch MXFP4 experts to `Mxfp4B12xMoEMethod`, while falling back non-FP4 FP8 MoE layers (e.g. FP8 draft/speculative layers) to `MoeRunnerBackend.TRITON` in `Fp8MoEMethod._resolve_moe_runner_backend` / `create_moe_runner`.
   - Intentionally kept `is_b12x()` out of `StandardDispatcher._keeps_global_expert_ids` so EP=1 and EP>1 local-expert mapping (`-1` invalid slots) work without `route_expert_map` (rejected by `b12x` `w4a8_mx`).

2. **`Mxfp4B12xMoEMethod` (`python/sglang/srt/layers/quantization/mxfp4_b12x_moe.py`)**:
   - Supports both standalone `b12x.moe.fused_moe.api` and vendored `flashinfer.experimental.b12x` (via `_compat.b12x`), exposing `is_b12x_available()`.
   - Loads W13 as `[up; gate]` (`load_up_proj_weight_first = True`), matching `b12x` `w13_layout="w13"`, with `fuse_routed_scaling_factor_in_topk = True`.
   - Zero-pads TP-sharded intermediate sizes to a multiple of **64** (`288 -> 320` under DeepSeek-V4.1 TP8, vs `384` for Humming/CUTLASS — saving 16.7% padded MoE weight width while hitting `n % 128 == 64` in-place `b12x` `n64_repack=True`), filling E8M0 scales via raw uint8 byte `127` (`1.0`).
   - Strictly validates gated SiLU (`silu`), rejects `gemm1_clamp_limit`, `gemm1_alpha`, `gemm1_beta`, and `apply_router_weight_on_input`, and passes pre-SiLU scalar `swiglu_limit`.
   - Calls `plan_weights` + `prepare_weights` for `w4a8_mx` / `fp4_e8m0_k32` and deletes raw weight/scale attributes after preparation so un-aliased pre-repack VRAM is reclaimed immediately.

3. **`b12x` Fused Runner (`python/sglang/srt/layers/moe/moe_runner/b12x.py`)**:
   - Registers `@register_fused_func("none", "b12x")`.
   - Handles empty batches (`m == 0`), pre-allocates caller-owned zero-initialized `output = torch.zeros_like(x)` before `plan.bind(...)` (required by `w4a8_phase2` atomic `scatter_add_bf16x2` and CUDA graph capture).
   - Caches `TPMoEScratchPlan` by `(weight_plan, num_topk, device, swiglu_limit, bucket_tokens)` with `route_num_experts=0` and `input_scales_static=True`.
   - Prepares and caches `compact_launches` for SM120 N64-repacked `micro` decode (`m <= 8`, `n % 128 == 64`), attaching it to `binding` so decode never fails with missing native launchers.
   - Splits dynamic prefill batches exceeding `plan.launch_plan.max_tokens_per_launch` into chunks, shares one grow-only per-device `uint8` scratch buffer in `get_resources().buffers` (allocated under `torch.inference_mode(False)`) for eager runs, and allocates graph-pool-scoped scratch during `torch.cuda.is_current_stream_capturing()` so captured decode graphs never suffer use-after-free when eager prefill grows the shared buffer.

4. **Launch Script (`scripts/rtx6000d_v41/launch_v41_rtx6000d.sh`)**:
   - `STAGE=prod` (`MOE_RUNNER_BACKEND=humming`) is unchanged.
   - Added `STAGE=b12x` opting into `MOE_RUNNER_BACKEND=b12x` with the same lossless/prod attention & S1a-OFF settings for clean A/B comparison.

## Prerequisites (Linux 8x RTX PRO 6000D, SM120)

Verify that either standalone `b12x` or FlashInfer with vendored `flashinfer.experimental.b12x` (plus `nvidia-cutlass-dsl`) is importable in the serving environment:

```bash
python3 -c "from sglang.srt.layers.moe.moe_runner.b12x import is_b12x_available, _import_b12x_fused_moe_api; print('available:', is_b12x_available()); api = _import_b12x_fused_moe_api(); print('api:', api.__name__, 'supported:', api.is_supported())"
```

## Linux 6000D Launch & A/B Verification Commands

### 1. Baseline (`STAGE=prod`, Humming MoE `288 -> 384`)

```bash
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=prod \
HOST_RAM_MODE=256g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
```

### 2. Candidate (`STAGE=b12x`, b12x W4A8_MX `288 -> 320` N64-repacked)

```bash
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
STAGE=b12x \
HOST_RAM_MODE=256g_cpu \
bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
```

*(With DSpark speculative decoding enabled, append your existing `--speculative-*` args; non-FP4 FP8 MoE draft layers automatically fall back to Triton while target MXFP4 experts use `b12x`.)*

### 3. Startup & Numerical Parity Smoke Checks

1. **Confirm weight prep & VRAM**: Check startup logs for:
   - `Padded DSv4 MXFP4 intermediate_size_per_partition from 288 to 320 for 64-element b12x W4A8 alignment.`
   - `Preparing DSv4 MXFP4 experts for b12x W4A8_MX`
   - Compare KV cache pool capacity & peak VRAM at `--mem-fraction-static 0.85` against `STAGE=prod`.
2. **Greedy output parity check** (`temperature=0`, fixed seed/prompts across `c=1` decode micro path `m<=8`, `c=16/64` dynamic decode, and `4K/16K/32K` chunked prefill):
   ```bash
   curl -s http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"deepseek-v41-flash","temperature":0,"max_tokens":128,"messages":[{"role":"user","content":"Derive the closed-form solution for the Fibonacci sequence step by step."}]}'
   ```
3. **A/B Throughput & Latency Sweep** (run identically against `STAGE=prod` and `STAGE=b12x`):
   - **Decode latency (micro path `m <= 8`)**: concurrency `c = 1, 2, 4, 8`, input `2048`, output `256` -> compare TPOT / ITL and inter-token jitter (verify CUDA graph replay works cleanly with zero dynamic allocations).
   - **Decode throughput (`m > 8` dynamic path)**: concurrency `c = 16, 32, 64`, input `2048`, output `256` -> compare output tok/s.
   - **Long-context Prefill (chunking path)**: input `8192` and `32768`, output `64` -> compare TTFT and verify dynamic `max_tokens_per_launch` chunking completes without errors.

## Tests (CPU-only on Windows)

Unit tests in `test/registered/unit/moe/test_mxfp4_b12x_moe.py` validate (on CPU with mocked `b12x` API — no GPU execution claimed):
- `288 -> 320` zero-padding + E8M0 `127` (`1.0`) scale fill + bit-exact FP32 SwiGLU mathematical identity (`[320]` vs `[288]`).
- Strict config validation (`gemm1_clamp_limit`, `gemm1_alpha`, `gemm1_beta`, non-SiLU, non-gated, `apply_router_weight_on_input`).
- `MoeRunnerBackend.B12X`, `MOE_RUNNER_BACKEND_CHOICES`, `Fp8Config.get_quant_method` dispatch, and `Fp8MoEMethod` -> `TRITON` fallback.
- Standalone vs vendored `flashinfer.experimental.b12x` dual-import resolution and clear missing-package error.
- Mocked `b12x` runtime contracts: `w13_layout="w13"`, `route_num_experts=0`, zero-initialized `output`, `0`-token batch guard, `max_tokens_per_launch` chunking, SM120 N64 `micro` `compact_launches` attachment, and shared grow-only `get_resources().buffers` scratch reuse.
