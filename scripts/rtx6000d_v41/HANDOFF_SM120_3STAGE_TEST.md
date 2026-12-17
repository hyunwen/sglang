# GPU Server Claude Testing Handoff: DeepSeek-V4.1-Flash SM120 3-Branch Stack

> **Audience**: Claude Code / engineer running on the **Linux 8× RTX PRO 6000D (84 GB, SM120)** Wentian server.
> **Date**: 2026-12-17
> **Repo**: `https://github.com/hyunwen/sglang.git` (`fork`)
> **Hardware**: Dual-socket UPI + 8× RTX PRO 6000D (SM120, no NVLink), `TP8 + Attention-DP8 + EP1`, `HOST_RAM_MODE=256g_cpu` or `512g_cpu`.
> **Status before this handoff**: All 3 branches were authored and verified on **Windows CPU only** (19/19 mocked/math CPU unit tests + `py_compile` + `bash -n` PASS). **Zero GPU kernel compilation, CUDA Graph capture/replay, `b12x` runtime, or 8-GPU accuracy/perf runs have been executed yet.**

---

## 1. Branch Stack & Exact Commits

All 3 branches are **linearly stacked** atop the verified production baseline `perf/rtx6000d-v41-prod`:

| Stage | Branch | Commit SHA | Core Changes | Detailed Branch Doc |
|---|---|---|---|---|
| **Base** | `perf/rtx6000d-v41-prod` | `7c87b4086a` | Verified 8×6000D prod baseline (`humming` MoE + SM120 fused MXFP4 DSA indexer + Triton FP8 `wo_a`, lossless `V4` KV) | `scripts/rtx6000d_v41/HANDOFF.md` |
| **Branch 1** | `perf/rtx6000d-v41-sm120-prefill` | `910018e89d` | Direct SWA `64`-token page store (`SGLANG_OPT_SM120_DIRECT_SWA_KV=1`, removes decode `256->64` split copy) + CPU affinity + opt-in SM120 Triton sparse MLA prefill (`SGLANG_OPT_SM120_SPARSE_PREFILL=1`, default `0`) | `scripts/rtx6000d_v41/HANDOFF_BRANCH1_PREFILL.md` |
| **Branch 2** | `perf/rtx6000d-v41-b12x-moe` | `a04733b8ef` | Opt-in `--moe-runner-backend b12x` (`STAGE=b12x`): `b12x` `w4a8_mx` MXFP4 MoE with `288 -> 320` N=64 in-place repack (vs Humming `384`), `hidden_size % 256 == 0` guard, CUDA-graph-isolated scratch, dynamic chunking, non-FP4 FP8 layer Triton fallback | `scripts/rtx6000d_v41/HANDOFF_BRANCH2_B12X.md` |
| **Branch 3** | `perf/rtx6000d-v41-fp4-kv` | `HEAD` (atop `1a5c208743`) | Opt-in `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4` (`STAGE=fp4kv`): `KVLayout.V41_FP4` (`288 B/tok`, `-50.8%` KV bytes vs `585 B/tok`) strictly for `c1`/`c2` (`compress_ratio in (1, 2)`), keeping SWA/`c4`/`c128`/NextN lossless `V4`; SM120 hybrid FlashInfer-SWA (base-2 LSE) + Triton `V41_FP4` (base-e LSE) reader & PyTorch fallback | `scripts/rtx6000d_v41/HANDOFF_BRANCH3_FP4_KV.md` |

> **Important A/B Isolation Note**: On Branch 1/2/3, `scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` defaults `SGLANG_SET_CPU_AFFINITY=1` and `SGLANG_OPT_SM120_DIRECT_SWA_KV=1` even under `STAGE=prod`. Therefore, for a **strict Run-0 baseline**, either checkout `perf/rtx6000d-v41-prod` (`7c87b4086a`) OR explicitly pass `SGLANG_SET_CPU_AFFINITY=0 SGLANG_OPT_SM120_DIRECT_SWA_KV=0 SGLANG_OPT_SM120_SPARSE_PREFILL=0`.

---

## 2. Step 0 — Pre-flight & Fast 1-GPU Kernel Verification (Run BEFORE Full 8-GPU Load!)

Do **not** start with a full 8-GPU 189 GB Engram model load before verifying dependencies and 1-GPU kernel parity. Catching any Triton/FlashInfer/`b12x` compile or numeric bug in a 10-second 1-GPU script saves 30+ minutes.

### 2.1 Sync Repo & Run Existing CPU Unit Tests

```bash
git fetch origin  # or: git fetch fork
git checkout perf/rtx6000d-v41-fp4-kv
git pull --ff-only

# Verify LF line endings & bash syntax on launch script
bash -n scripts/rtx6000d_v41/launch_v41_rtx6000d.sh

# Run all 3 stacked unit test suites (19 tests total)
python3 test/registered/unit/attention/test_dsv4_sm120_prefill_and_direct_swa.py -v
python3 test/registered/unit/moe/test_mxfp4_b12x_moe.py -v
python3 test/registered/unit/attention/test_dsv4_sm120_fp4_kv.py -v
```

### 2.2 Check Environment Dependencies (SM120 / FlashInfer / `b12x` / Triton)

```bash
python3 - <<'PY'
import torch, triton, flashinfer
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cap:", torch.cuda.get_device_capability(0))
print("triton:", triton.__version__, "flashinfer:", flashinfer.__version__)
from sglang.srt.layers.moe.moe_runner.b12x import is_b12x_available, _import_b12x_fused_moe_api
print("b12x available:", is_b12x_available())
if is_b12x_available():
    api = _import_b12x_fused_moe_api()
    print("b12x api:", api.__name__, "is_supported():", api.is_supported())
PY
```

If `b12x available: False`, note whether standalone `b12x` or `flashinfer.experimental.b12x` + `nvidia-cutlass-dsl` is missing — **do not block Branch 1 or Branch 3 (`MOE_RUNNER_BACKEND=humming STAGE=fp4kv`) if `b12x` is not yet installed**.

### 2.3 Mandatory 1-GPU Micro-Kernel Parity & CUDA-Graph Checks

Run targeted 1-GPU (`CUDA_VISIBLE_DEVICES=0`) Python verification scripts for each branch before launching 8-GPU serving:

1. **Branch 1 GPU micro-check (`triton_sparse_mla_prefill.py`)**:
   - Call `sparse_mla_prefill_dsv4` (`python/sglang/kernels/ops/attention/dsv4/triton_sparse_mla_prefill.py`) on CUDA with `D_QK=512, D_V=512`, `H=16` (TP8 real heads) and `H=64`, `topk=2048` (with `-1` padding and `attn_sink` both `Tensor` and `None`).
   - Compare output against FP32 PyTorch reference (`max_abs_err`, `rel_l2`, `cos_sim`).
   - Watch for Triton compilation errors, shared-memory overflow on SM120, or `NaN` when all indices for a row are `-1`.

2. **Branch 2 GPU micro-check (`mxfp4_b12x_moe.py` + `b12x.py`)**:
   - If `is_b12x_available()` and `api.is_supported()`:
     - Construct synthetic MXFP4 experts with `num_experts=64` (or `256`), `hidden_size=5120`, `intermediate_size_per_partition=288` (padded to `320` via `Mxfp4B12xMoEMethod`), `topk=8`, `swiglu_limit=7.0` (and `None`).
     - Test forward across **all three execution regimes**:
       - Micro decode (`m = 1, 4, 8`) — verifies `n64_repack` + `_compact_launches` attachment.
       - Dynamic decode (`m = 16, 64, 256`).
       - Chunked prefill (`m = 4096` or `> max_tokens_per_launch`).
       - Empty batch (`m = 0`).
     - **CUDA Graph + Eager Interleave Stress Test**: Capture a CUDA Graph for `m = 4`, then run eager `m = 4096` (which grows `get_resources().buffers["b12x_moe_scratch:cuda:0"]`), then replay the captured `m = 4` graph 5 times and verify bit-identical output + zero CUDA illegal memory access.
     - Compare `b12x` output numerically against Humming or dequantized BF16 reference (expect W4A8_MX FP8-activation precision, cosine similarity `> 0.995`).

3. **Branch 3 GPU micro-check (`flash_mla_sm120_triton.py` + `flash_mla_sm120.py` + `c1.cuh`/`c2.cuh`)**:
   - Pack random BF16 K/V into both `KVLayout.V4` (`584 B/tok`, SWA main cache) and `KVLayout.V41_FP4` (`288 B/tok`, compressed `c1`/`c2` extra cache via `dsv41_kv_quant_reference` AND via SGLang's CUDA store kernel `fused_store_cache` / `c1_decode_norm_rope_store` / `c2_decode_norm_rope_store` to confirm SM120 `<cuda_fp4.h>` writes match the reference bit-for-bit!).
   - Compare `flash_mla_sm120` in `SGLANG_SM120_FLASHMLA_BACKEND=flashinfer` (hybrid FlashInfer-SWA + Triton `V41_FP4`), `triton`, and `torch` (`_sm120_sparse_decode_fwd`) across:
     - `T = 1, 8, 64` (`s_q = 1` and `s_q = 4`, testing `_flash_mla_flashinfer` split-K).
     - `T = 65, 128` (`s_q = 1` and `s_q = 4`, testing `_flash_mla_sm120_prefill`).
     - Edge cases: `topk_length = 0` (empty SWA), `extra_topk_length = 0` (empty FP4), both `0`, `attn_sink` set vs `None`, `-1` indices.
   - **CUDA Graph capture/replay test** of hybrid `flash_mla_sm120` with `V41_FP4` extra cache (`T = 1, 8, 32`) — confirm zero host sync / capture errors and bit-exact replay vs eager.

---

## 3. Step 1 — 8× RTX PRO 6000D Staged Test Matrix

Use `HOST_RAM_MODE=512g_cpu` (or `256g_cpu` if still on 256 GiB) and your standard `MODEL_PATH` (e.g. `/data/models/DeepSeek-V4.1-Flash`). If your production setup uses DSpark (`--speculative-*` / `--enable-decoder-swa-bounded-replay`), append the exact same flags across all runs so comparisons are strictly apples-to-apples.

| Run ID | Goal | Branch / Command | Startup Log Must Confirm |
|---|---|---|---|
| **Run 0** | **Strict Prod Baseline** | `git checkout perf/rtx6000d-v41-prod` (`7c87b4086a`)<br>`MODEL_PATH=$MODEL_PATH STAGE=prod HOST_RAM_MODE=$RAM bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` | `humming` MoE, lossless `V4` KV (`585 B/tok`), SM120 fused indexer + FP8 `wo_a` |
| **Run 1A** | **Branch 1: Direct SWA (`64`) + CPU Affinity** | On `perf/rtx6000d-v41-sm120-prefill` (or `fp4-kv`):<br>`STAGE=prod SGLANG_SET_CPU_AFFINITY=1 SGLANG_OPT_SM120_DIRECT_SWA_KV=1 SGLANG_OPT_SM120_SPARSE_PREFILL=0 bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` | Direct SWA active (`swa_key_page_size=64`), no `256->64` page-split copy in decode |
| **Run 1B** | **Branch 1: + SM120 Triton Sparse Prefill** | Same as Run 1A with `SGLANG_OPT_SM120_SPARSE_PREFILL=1` | Prefill dispatches `sparse_mla_prefill_dsv4` (`not is_sm120` gate bypassed) |
| **Run 2** | **Branch 2: `b12x` W4A8_MX MoE (`288->320`)** | On `perf/rtx6000d-v41-b12x-moe` (or `fp4-kv`):<br>`STAGE=b12x bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` | Log shows `Padded DSv4 MXFP4 intermediate_size_per_partition from 288 to 320`, `Preparing DSv4 MXFP4 experts for b12x W4A8_MX`, KV layout remains lossless `V4` |
| **Run 3A** | **Branch 3 Isolated: `V41_FP4` KV + Humming MoE** | On `perf/rtx6000d-v41-fp4-kv`:<br>`MOE_RUNNER_BACKEND=humming STAGE=fp4kv bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh` | Log shows `FP4KV mode: V41_FP4 c1/c2 compressed KV (288 B/tok; layout=fp4) + MoE=humming`, `c1`/`c2` pool bytes drop `585 -> 288 B/tok`, `full_tokens` capacity jumps sharply |
| **Run 3B** | **Full 3-Branch Stack (`Direct SWA + b12x + FP4 KV`)** | On `perf/rtx6000d-v41-fp4-kv`:<br>`STAGE=fp4kv bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh`<br>*(Optionally test `+ SGLANG_OPT_SM120_SPARSE_PREFILL=1` as **Run 3C** only if Run 1B passed and won TTFT)* | Both `b12x` `288->320` AND `V41_FP4` `c1/c2` active simultaneously |

---

## 4. Step 2 — Correctness, Long-Context & Performance Suite (Per Run)

> **Critical Branch 3 Testing Trap**: Short prompts (`< 2K` tokens) sit primarily inside the SWA window (`V4` lossless) and barely exercise `c1`/`c2` compressed KV (`V41_FP4`). For **Run 3A / 3B**, you **must** test contexts `>= 8K`, `32K`, and `64K–128K` so `c1`/`c2` compressed pages are actively written and read by the hybrid FlashInfer-SWA + Triton-FP4 path!

Execute the same checklist on each run (external endpoint `http://127.0.0.1:8000` via sticky proxy, or `:30000` direct):

1. **Startup & Memory Telemetry**
   - Record from server logs: model load time, peak VRAM during load, post-load free VRAM, `full_tokens` / KV pool token capacity per rank at `--mem-fraction-static 0.85`, CUDA Graph capture success & capture time.
2. **Numerical / Functional Sanity**
   - Greedy (`temperature=0`) multi-turn + math/code + tool-call/JSON generation at `2K`, `16K`, and `64K` prompt length.
   - If DSpark speculative decoding is enabled: verify accept length / acceptance rate does not regress abnormally (catches subtle `s_q > 1` / `T > 64` verify bugs in Branch 1/2/3).
   - **PPL / Accuracy evaluation** (using the server's existing WikiText / long-context PPL or eval script, consistent with `HANDOFF.md`'s `±0.5%` gate for lossless/low-loss runs; for Branch 3 FP4 KV, report exact PPL delta and long-context needle retrieval accuracy at `32K`/`64K`/`128K`).
3. **Latency & Throughput Sweep**
   - **Short-to-medium Decode (micro + dynamic MoE regimes)**: `in=2048, out=256` at concurrency `c = 1, 4, 8, 16, 32, 64` -> record TTFT (p50/p95), TPOT/ITL (ms/tok), output tok/s.
   - **Long-context Prefill & Decode (exercises Branch 1 sparse prefill + Branch 2 chunking + Branch 3 `c1`/`c2` FP4 KV)**:
     - `in=8192, out=256` at `c = 1, 8, 32, 64`.
     - `in=32768, out=128` at `c = 1, 8, 16`.
     - `in=65536` or `131072`, `out=128` at `c = 1, 4, 8` (verify no OOM, measure KV capacity advantage of Run 3A/3B over Run 0).
4. **Stability / Interleave Check**
   - Send concurrent mixed workload (simultaneous `32K` cold prefill + `c=8` active decode) for 3–5 minutes to verify:
     - Branch 1 Direct SWA + bounded replay stability.
     - Branch 2 CUDA-graph scratch isolation under eager prefill buffer growth.
     - Branch 3 hybrid FlashInfer-SWA + Triton-FP4 stability across `T <= 64` and `T > 64` transitions.

---

## 5. Known Watchpoints & Triage Hints

- **Branch 1 (`SGLANG_OPT_SM120_DIRECT_SWA_KV=1`)**:
  - If garbled output appears only when SWA evicts/wraps (`> SWA window`), check `get_swa_key_page_size()` callers in `deepseek_v4_memory_pool.py` and `deepseek_v4_backend.py`; instant rollback: `SGLANG_OPT_SM120_DIRECT_SWA_KV=0`.
- **Branch 1 (`SGLANG_OPT_SM120_SPARSE_PREFILL=1`)**:
  - `triton_sparse_mla_prefill.py` loads `D_QK=512, D_V=512` split into `256+256` halves. If SM120 shared memory / register pressure makes it slower than FlashInfer prefill, keep `SGLANG_OPT_SM120_SPARSE_PREFILL=0` (its default) and report both numbers.
- **Branch 2 (`STAGE=b12x`)**:
  - `b12x` requires `b12x.moe.fused_moe.api` (or `flashinfer.experimental.b12x`) + `nvidia-cutlass-dsl`.
  - If `m <= 8` decode fails inside `b12x_moe_fp4`, check whether `_import_b12x_compact_launches` resolved `_compact_launches` for the installed `b12x` version.
  - Watch `c=1..8` TPOT vs `humming` AND `c=16..64` throughput vs `humming` — only recommend `b12x` if it wins (or ties with clear VRAM gain) without accuracy regression.
- **Branch 3 (`STAGE=fp4kv`)**:
  - **Two-pass latency vs capacity trade-off**: Because FlashInfer SM120 rejects `extra_fp4=True` for `DSV4`, Branch 3 runs FlashInfer on SWA (`V4`) and Triton `_tiled_sparse_v41_fp4_kernel` on `c1`/`c2` (`V41_FP4`), then merges LSE. Measure carefully:
    1. How much `full_tokens` KV capacity increases (`-41.4%` per-layer compressed pool footprint including 132 B indexer).
    2. How many ms/step the Triton FP4 pass adds on `8K`/`32K`/`128K` decode (`c=1` vs `c=64`).
    3. Exact PPL and long-context retrieval delta vs lossless `V4`.
  - Debug isolation toggle: if `flashinfer` hybrid mode shows mismatch vs expectations, test `SGLANG_SM120_FLASHMLA_BACKEND=triton` and `SGLANG_SM120_FLASHMLA_BACKEND=torch` on a single request to pinpoint whether any discrepancy is in `c1`/`c2` write (`store_row_fp4`), Triton `V41_FP4` read, or base-2/base-e LSE merge (`out_lse * ln(2)`).

---

## 6. Expected Deliverable from GPU Server Claude

Please reply with a concise, factual report (no omitted failures, no guessed metrics) containing:

1. **Step 0 Micro-Kernel Table**: PASS/FAIL + numerical error (`max_abs_err` / `cos_sim`) + CUDA Graph interleave result for Branch 1, Branch 2, Branch 3.
2. **Capacity & Startup Table** across Runs `0 / 1A / 1B / 2 / 3A / 3B`: peak VRAM, `full_tokens` KV capacity/rank, CUDA Graph capture status.
3. **Accuracy & Stability Table**: greedy parity, PPL delta vs Run 0, long-context (`32K`/`64K`/`128K`) retrieval/tool-call pass rate, DSpark accept length (if enabled).
4. **Performance Matrix**: TTFT, TPOT/ITL, output tok/s across `c = 1, 4, 8, 16, 32, 64` and `in = 2K, 8K, 32K, 64K/128K`.
5. **Go / No-Go Verdict per Branch**:
   - Branch 1 (`Direct SWA` vs `Triton Sparse Prefill`): keep ON / keep opt-in / fix needed.
   - Branch 2 (`b12x` W4A8_MX `288->320`): promote over `humming` / keep opt-in / fix needed.
   - Branch 3 (`V41_FP4` `c1/c2` KV): worth deploying for high-concurrency/long-context / Triton kernel needs optimization / fix needed.
   - If any bug is hit, include the exact stack trace, minimal repro command, and root-cause hypothesis (or fix PR/commit if straightforward).
