# DeepSeek-V4.1-Flash 联想问天（8× RTX PRO 6000D）部署与优化 Handoff

- **日期**：2026-12-13
- **目标硬件**：单台联想问天双路 UPI + **8× RTX PRO 6000D 84GB**（SM120，无 NVLink，无 PCIe Switch；参考跨 Socket UPI 实测带宽约 `14.8 GB/s`）
- **Host 内存规划**：当前 **`256 GiB`**（今明两天过渡期），两天后升级为 **`512 GiB`**
- **软件基线**：`fork` (`https://github.com/hyunwen/sglang.git`) 基于正式 **`v1.0.0` release tag**（[`168f85b3a1`](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，`2026-11-30`，`python/pyproject.toml` 依赖 `flashinfer_python[cu13]==0.7.4`）
- **部署策略**：先做完单机极致性能（`TP8 + Attention-DP8 + EP1`）；双机 RDMA 跨机 `8P+8D` PD 分离留到单机稳定后的下一阶段；所有改动按 **“先 100% 无损 → 再微有损 → 按收益评估重型有损”** 递进。

---

## 一、Git 分支结构与改动清单

在 `https://github.com/hyunwen/sglang.git` 上提供三个按定位严格叠栈（`rebase`）的分支：

| 分支名 | Base / 关系 | 定位 | 核心改动摘要 |
|---|---|---|---|
| **`perf/rtx6000d-v41-lossless`** | 基于正式 `v1.0.0` (`168f85b3a1`) | **Stage 1 纯无损底座 + 部署包** | `W4-3`、`W4-1`、`CUTLASS Prefill`、`mhc_post_exact`、`MXFP4 288→384`（供未来 `8P` 用）；启动默认走实测单机更优的 **`humming` + `0.85`** |
| **`perf/rtx6000d-v41-prod`** | 叠于 `perf/rtx6000d-v41-lossless` | **8×6000D 生产主分支（推荐）** | 原生合入经 8×6000D 实测验证的 **SM120 fused MXFP4 DSA Indexer + TP8 原生 FP8 `wo_a`**（不改 `humming` MoE，不接管 `b12x`/`Recall`/`SPS`，带一键关闭 env） |
| **`perf/rtx6000d-v41-s1a`** | 叠于 `perf/rtx6000d-v41-prod` | **可选跨 UPI FP8 压测分支（默认全关）** | 仅作保留：将 **`SGLANG_ENABLE_DP_GATHER_FP8_DECODE`** 从存在多卡越界缺陷的 Prefill `SGLANG_ENABLE_DP_GATHER_FP8` 彻底解耦，默认全关 `0` |

对应离线 patch 也保留于工作区 `patches/rtx6000d_v41/` 目录（若需手工 `git apply` 到已有目录）。

---

## 二、为什么必须这样改？（原方案 4 大慢因与针对性修正）

参考 [`xtier_86kd` Wave 4 架构报告](https://github.com/a775828b-dot/xtier_86kd) 与 [Issue #17 #7238441617](https://github.com/a775828b-dot/xtier/issues/17#issuecomment-7238441617)，旧 `6000D` 方案慢的根因及对应处理如下：

### 1. Stage 0（0 行补丁，纯配置/环境修复）
1. **纠偏 `--ep-size 8` 跨 UPI 拥堵**：双路问天无 NVLink 且无 PCIe Switch，`xtier_86kd` 实测跨 UPI 的 `EP8` MoE AllToAll 耗时 **`833.7 ms`** vs `TP8` 仅 **`9.66 ms`（慢 86.3×）**。必须锁死 **`--tp-size 8 --attn-dp-size 8 --ep-size 1 --enable-dp-lm-head --enable-dp-attention-local-control-broadcast`**（同时弃用 1.0 已移除的 `--dp-size 8 --enable-dp-attention`）。
2. **显式开启 `--fp8-gemm-backend flashinfer_cutlass`**：避免 Dense `32×32` block-FP8 落回无 SM120 tuned config 的 Triton（Decode 慢 **1.5–4.6×**）。
3. **关闭未验证 P2P 的 Custom AllReduce + 开启 Prefill `gatherv` + THP**：在双路 UPI 默认配 `--disable-custom-all-reduce` 与 `NCCL_P2P_LEVEL=PHB`（建议上机后用 `nvidia-smi topo -m` 实测 `PHB` vs `SYS`）；设 `SGLANG_DP_USE_GATHERV=1`、`SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1` 与 `/sys/kernel/mm/transparent_hugepage/shmem_enabled=advise`。
4. **修复多协议前缀粘性路由**：原生 `sglang_router` 缺少 Claude Code `/v1/messages` 与 `/v1/responses` 粘性识别（命中 `4.7%` vs `99.5%`）。配套 [`dp_sticky_proxy.py`](dp_sticky_proxy.py) 封装 Apache-2.0 的 [`tf500_dp_router.py`](tf500_dp_router.py)，在代理层计算累计前缀摘要并注入 SGLang 1.0 四条路由均支持的 `X-Data-Parallel-Rank` 请求头。

### 2. Stage 1（5 处严格无损核心 Patch，共 `+316/-20` 行）

| 优化编号 | 修改文件 | 改动原因与机制 | 无损性与一键回滚 Env |
|---|---|---|---|
| **1A (`W4-3`)** | `python/sglang/srt/distributed/parallel_state.py`<br>`python/sglang/srt/distributed/device_communicators/pynccl.py` | 上游 `all_gatherv` 已对等长做 `sizes=None` 直通 `ncclAllGather`，但 `reduce_scatterv` 缺失该分支，导致等长仍拆成 8 次跨 UPI 串行 `ncclReduce`。补上等长且输入输出连续的 `ncclReduceScatter` 快路径，并为 `PyNcclCommunicator.group_start/group_end` 补 `_group_depth` 嵌套计数防止多 tensor 组合误闭合 group。 | **100% 数学等价无损**<br>回滚：`SGLANG_DP_FAST_COLLECTIVE=0` |
| **1B (`W4-1` + `Protect 2048`)** | `python/sglang/srt/managers/scheduler.py`<br>`python/sglang/srt/managers/scheduler_components/dp_attn.py` | 上游开启 `--prefill-decode-interval 20` 时 `nothing_decodes and not self.require_mlp_sync` 令 DP 模式即使全卡空闲也在每个 Prefill chunk 间空等 20 步。我们在 `MLPSyncBatchInfo` 复用现有 all-gather 新增第 13 列 `has_running_decode` 与可变状态 `DPDecodeState`（同时兼容开启/关闭 DSpark）：全 8 卡无活跃 Decode 时锁步归零 interval，配合 `--chunked-prefill-size 32768` 拉满冷 Prefill；只要任意卡存在活跃 Decode（本地或远端）立刻恢复 interval=20 保护并将 chunk 动态限缩至 `2048` 保护 TPOT。 | **100% 纯调度无损**<br>回滚：`SGLANG_DP_IDLE_INTERVAL_RESET=0`<br>`SGLANG_DP_DECODE_PROTECT_CHUNK=0` |
| **1C (CUTLASS Prefill + Autotune)** | `python/sglang/srt/layers/quantization/fp8_utils.py`<br>`python/sglang/srt/models/deepseek_v4.py` | 上游 `_b12x_or_cutlass_mxfp8_linear` 把所有 `K % 128 == 0` 全部塞给小批 kernel `b12x`（实测 `M=49152` 时 `1,156 ms` vs CUTLASS `815 ms`/40 层），且 `autotune_prefill_kernels()` 跳过 `is_flashinfer_cutlass()`。修改按 `rows < 768 -> pinned b12x`、`rows >= 768 -> autotuned cutlass` 分流，并修复开启 `autotune_prefill_kernels()` 后 `fp8.py` 传入 `pin_tactic` 导致与硬编码 `pin_tactic=True` 冲突的 `TypeError`。 | **100% 同权重等价计算**<br>调参：`SGLANG_SM120_MXFP8_CUTLASS_MIN_M=768` |
| **1D (`mhc_post_exact`)** | `python/sglang/srt/models/deepseek_v4_mhc.py` | `T > 384` 时 `deepseek_v4_mhc.post` 退回 PyTorch `post_torch_impl`，构造 `[T, 4, 4, 5120]` 广播中间张量造成 `60.1 ms` + **`22.5 GiB` 瞬时峰值显存**，与 `32K` chunk + `0.85` 显存利用率组合极易 OOM。移植开源 `xtier` 基于 FP32 `rn` PTX 指令树的 Triton `_mhc_post_exact_kernel`，消除临时广播显存尖刺。 | **FP32 精确逐位对齐无损**<br>回滚：`SGLANG_OPT_MHC_POST_TRITON=0` |
| **1E (`MXFP4 pad(128)`)** | `python/sglang/srt/layers/quantization/mxfp4_flashinfer_cutlass_moe.py` | `DP8 + EP1` 下路由专家维 `2304 / 8 = 288` 无法被 `128` 整除，上游 `Mxfp4FlashinferCutlassMoEMethod.create_weights` 直接抛 `ValueError`。放行 `intermediate % 32 == 0` 并在 `process_weights_after_loading` 对 `w13` / `w2` 做 `288 → 384` 零填充 + `1.0`（`0x7f`）E8M0 scale 对齐。<br>**8×6000D 实测结论**：相比 `humming`（`1.0.0` 已在 `humming_utils.py` 中对 `w13=576→768, w2=288→384` 对齐），`flashinfer_mxfp4` Prefill 快 `8–20%`、cold TTFT `-11–19%`，但 `cutlass_fused_moe` 动态 ~`3.84 GiB` workspace 导致 `0.85` 下 `c=64` prefill OOM、`0.82` KV 容量 `-65%` 且 `c<=8` Decode 慢 `5–10%`。因此单机默认继续使用 **`MOE_RUNNER_BACKEND=humming`**，该补丁保留供未来双机 PD 分离的 **`8P` Prefill 节点**启用。 | **100% 数学无损（`silu(0)*0=0`）**<br>单机默认 `humming`；`8P` 切换 `MOE_RUNNER_BACKEND=flashinfer_mxfp4` |

### 3. `perf/rtx6000d-v41-prod`（实测生产主分支：`lossless + SM120 Indexer + FP8 wo_a`）
8×6000D 在保持 `humming` MoE（`0.85`）不变的前提下，仅合入两项 SM120 Attention/Indexer 内核优化即可获得显著且稳定的 Decode 与容量收益（PPL 全程 `±0.1%` 优于 `0.5%` 门限、`64/64` 通过）：
- **2B-1（`SGLANG_SM120_FUSED_INDEXER=1`）**：集成 FlashInfer Apache-2.0 `experimental/sm120_dsa_indexer` 融合 MXFP4 Prefill / Paged Decode Top-K（含 `csrc/`），替换 `FullTopKIndexer._deep_gemm_prefill` 的 FP32 logits 实体化及 `DenseBlocksBackend` 的 Triton BF16 反量化退回，低并发贡献最大。
- **2B-2（`SGLANG_DSV41_WO_A_TRITON=1`）**：针对 TP8 `(1, 1024, 4096)` 未命中官方 TP4 `(2, 1024, 4096)` fast_path 的问题，在加载校验逐比特无误（`fp8 * e8m0_scale == bf16` 且相对误差 ≤ `1e-3`）时保留原生 `[32,32]` FP8 权重与 Triton 分组 einsum，节省 `1.25 GiB` 显存（配合 Indexer 使 KV 净增 `+6.2%`：`6.95M → 7.38M tok/rank`）。
- **组合实测**：`8k c=1` `ms/step` `29.5 → 25.3 (-14.2%)`、`c=32 -5.6%`、`c=64 -1.4%`、`128k c=64 -7.5% (TPOT -4%)`。任意时刻可设 `SGLANG_SM120_FUSED_INDEXER=0`、`SGLANG_DSV41_WO_A_TRITON=0` 一键退回纯 `lossless + humming`。

### 4. `perf/rtx6000d-v41-s1a`（可选低损分支，默认全关 `0`）
- **改动文件**：`python/sglang/srt/layers/dp_attention.py`、`python/sglang/srt/environ.py`
- **原因与机制**：Decode CUDA Graph 内将 `dp_gather` 由全量 BF16（`10,240 B/行`）打包压缩为定长 FP8 + FP32 scales（`5,280 B/行`）。实测 PPL `+0.07%`、`c=64 -6.3%` 但 `c=8/32` 在跨 session `±10%` 噪声内；同时排查出上游 `SGLANG_ENABLE_DP_GATHER_FP8=1`（Prefill FP8 `gatherv`）在 `>= 2` DP rank 同时有数据时触发 CUDA 越界崩溃。因此本分支已将 `SGLANG_ENABLE_DP_GATHER_FP8_DECODE` 与 Prefill `SGLANG_ENABLE_DP_GATHER_FP8` **彻底解耦**，且两者默认均设为 `False`。

### 4. 明确不合入的已证伪项（避坑）
- ❌ `W4-2` 共享内存忙轮询（实测把 scheduler CPU 推高至 `65%` / `dp_controller` `94%`）
- ❌ `W4-4` 下探 Decode 图门限（`< 1024`）
- ❌ `W4-5` / 盲开 `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1`（DSpark `compact` 下存在兼容拒绝或无净收益）
- ❌ `--ep-size 8`

---

## 三、`256 GiB → 512 GiB` Host 内存（Engram 189 GB）过渡做法

DeepSeek-V4.1-Flash 第 1/14 层两张 Engram 表实重 **`189 GB`（`~188.8 GiB`）**：

1. **当前 `256 GiB` 过渡期（今明两天）**：
   - **优先模式 `HOST_RAM_MODE=256g_cpu`**：脚本启动前执行 `drop_caches` 释放 OS 页缓存，使用 `--engram-config '{"placement":"cpu","replication":"per_node"}' + SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1`（由 `tp_rank 0` 建单份 `memfd` 共享，留约 `~67 GiB` 给 8 worker RSS）。
   - **防 OOM 保底 `HOST_RAM_MODE=256g_nvme`**：若并行加载 Safetensors 期间因宿主机 RSS 峰值触及 256 GiB OOM，可使用开源 [`xtier`](https://github.com/a775828b-dot/xtier) 的 `XTIER_ENGRAM_ROWS=nvme`（编译 `libxtier_tables.so`，表留本地 NVMe SSD 走 `O_DIRECT` + W-TinyLFU 行缓存，内存仅约 `~38 GiB`，**100% 无损**）平滑撑过这两天。
2. **两天后升级 `512 GiB`**：
   - 无条件切 **`HOST_RAM_MODE=512g_cpu`**（`per_node` + Host Staging），剩余内存 `~323 GiB`，0 盘 I/O 开销，不建议上 `per_socket`（两份 `377.6 GiB` 在 512 GiB 仍过紧）。

---

## 四、问天机上线与分步实测命令

拉取您的 fork 后，按下面 4 步从无损到有损逐级对比吞吐与精度（外部流量走 `:8000` 粘性代理，SGLang 服务在 `:30000`）：

```bash
# 0) 在问天服务器上同步 fork 分支
git clone https://github.com/hyunwen/sglang.git -b perf/rtx6000d-v41-lossless
cd sglang
```

1. **Stage 0 基线对照**（仅用 0-patch 配置调优参数；`STAGE=stage0` 自动禁用 Stage 1/2A 开关，可直接与原方案对比配置增益）：
   ```bash
   MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
   STAGE=stage0 HOST_RAM_MODE=256g_cpu \
   bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
   ```
2. **Stage 1 严格无损对照（分支 `perf/rtx6000d-v41-lossless`，`humming + 0.85`）**：
   ```bash
   git checkout perf/rtx6000d-v41-lossless
   MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
   STAGE=stage1 HOST_RAM_MODE=512g_cpu \
   bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
   ```
3. **生产主分支（推荐日常线上：**`perf/rtx6000d-v41-prod`**，`humming + SM120 Indexer + FP8 wo_a`）**：
   ```bash
   git checkout perf/rtx6000d-v41-prod
   MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
   STAGE=prod HOST_RAM_MODE=512g_cpu \
   bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
   ```
   - 256 GiB 内存过渡期同样设 `HOST_RAM_MODE=256g_cpu`（OOM 时 fallback `256g_nvme`）。
4. **Stage 2A 可选仅 Decode FP8 `dp_gather`（分支 `perf/rtx6000d-v41-s1a`，默认关）**：
   ```bash
   git checkout perf/rtx6000d-v41-s1a
   MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
   STAGE=stage2a HOST_RAM_MODE=512g_cpu \
   bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh
   ```
   - `STAGE=stage2a` 仅开 `SGLANG_ENABLE_DP_GATHER_FP8_DECODE=1`，**保持 Prefill `SGLANG_ENABLE_DP_GATHER_FP8=0` 关闭**，避开上游 Prefill FP8 gatherv 多卡越界缺陷。
5. **验收指标与后续 PD 规划**：
   - **质量门禁**：相对 Stage 1 无损基线，3 段代码语料 PPL 偏差需 **≤ ±0.5%**，`cap len: 1.00 = 0`，0 OOM。
   - **性能对照**：冷 Prefill（`8×80K` / `8K×64` 两阶段 TTFT & tok/s）、混跑活跃 Decode 保护（`C1/C8/C32/C64` TPOT）、KV 池容量（`tok/rank`）及 Coding Agent 回放（`curl http://127.0.0.1:8000/router_stats` 看 `sticky_hit_rate_pct`）。
   - **双机 PD 分离与超长 KV 演进**：双机 RDMA `8P + 8D` 部署已拆分为独立分支 **`perf/rtx6000d-v41-rdma`**（叠于 `perf/rtx6000d-v41-prod` 之上），详见 [HANDOFF_PD_RDMA.md](HANDOFF_PD_RDMA.md)（含 `CP8` Indexer 兼容修复、`ib_map.json` NUMA 巡检、`launch_pd_prefill.sh` / `launch_pd_decode.sh` / `launch_pd_router.sh` 及 `sgl-router 1.0` 对齐）；若后续高并发长上下文超单机 `7.38M tok/rank` FP8 KV 上限，再评估升级 FlashInfer ≥ `0.7.6` 接入 `V41_FP4` 混合 KV。

---

## 五、本机已跑验证 vs 实机待验边界

- **本机 Windows 已通过检查**：`bash -n launch_v41_rtx6000d.sh` 语法检查（exit 0，LF 换行）、修改后 SGLang 核心文件的 AST/字节码编译、`dp_sticky_proxy.py` + `tf500_dp_router.py` HTTP/SSE 桩全链路粘性回放、以及 CPU PyTorch 2.3.1 + 轻量级 Triton/CUDA 桩对核心调度、路由、嵌套 group、打包解包、128 对齐 pad 及 `wo_a`/SM120 Indexer 接入的单测。
- **需在问天 8×6000D 实机完成验证**：GPU CUDA/Triton 内核（含 `sm120_dsa_indexer` `.cu` JIT）编译与执行、8 卡 NCCL 跨 UPI 集合延迟、以及全并发 matrix PPL 与吞吐对比。
