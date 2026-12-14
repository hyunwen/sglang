# DeepSeek-V4.1-Flash 双机联想问天 RDMA PD 分离（`8P + 8D`）部署 Handoff

- **分支定位**：`perf/rtx6000d-v41-rdma`（直接叠于已推送的 [`perf/rtx6000d-v41-prod`](HANDOFF.md) `7c87b4086a` 之上，底座为 SGLang `v1.0.0` `168f85b3a1`）
- **目标硬件**：2 台联想问天双路 UPI 服务器，每台 **8× RTX PRO 6000D 84GB**（SM120，无 NVLink，无 PCIe Switch；跨 Socket UPI 约 `14.8 GB/s`）、**`512 GiB` Host RAM**、节点间 RDMA 互联（RoCEv2 / InfiniBand）
- **模型**：DeepSeek-V4.1-Flash（`TP8 + EP1` 单机物理边界，`per_node` Engram `~188.8 GiB`）

---

## 一、本分支相对 `perf/rtx6000d-v41-prod` 新增的代码与部署包

### 1. 代码修复（1 处核心 CP8 安全拦截）
- **修改文件**：`python/sglang/kernels/ops/attention/dsv4/sm120_dsa_indexer.py`（`try_sm120_full_topk_prefill`）
- **根因**：SGLang 在 `deepseek_v4_backend.py` 的 `_forward_low_ratio_sources_cp()` 中开启 `--enable-prefill-cp --cp-strategy interleave` 时，传给 `FullTopKIndexer.topk_prefill()` 的 `inputs.row_shard` 为 `None`、`inputs.req_rows` 为 `None`，且 `inputs.positions` 为步长 `cp_size=8` 的交织序列（如 `[0, 8, 16, ...]`）。而 `sm120_dsa_indexer.py` 中的 `ragged_mxfp4_topk()` 按 `q_causal_offsets[req] + local_row`（步长 1）计算因果掩码上界；若不在 `CP` 下退回，会导致 `8P (CP8)` 静默按错误因果位置筛选 Top-K。
- **修复**：在 `try_sm120_full_topk_prefill` 增加 `get_cp_strategy() is not None` 拦截，开启 Context Parallel 时自动返回 `False` 走 SGLang 原生 CP-aware `FullTopKIndexer._deep_gemm_prefill`，非 CP 场景（`8D` Decode 与 `DP8` Prefill）继续全速走 SM120 融合内核。

### 2. 新增双机 RDMA 部署套件（`scripts/rtx6000d_v41/`）

| 文件 | 作用 |
|---|---|
| [`rdma_preflight.sh`](rdma_preflight.sh) | 上机前 OS/NUMA/RDMA 巡检并按 GPU PCIe `numa_node` 自动生成 `/etc/sglang/ib_map.json` |
| [`pd_common.sh`](pd_common.sh) | `launch_pd_prefill.sh` 与 `launch_pd_decode.sh` 共用的 UPI/Mooncake/DSpark/SWA 环境与校验封装 |
| [`launch_pd_prefill.sh`](launch_pd_prefill.sh) | Node P（`8P`）启动脚本：默认 `CP8 + TP8 + EP1 + flashinfer_mxfp4 @ 0.80`（可切 `dp8`、可开 `CHECKSUM=1` / 保守 `HICACHE_RATIO`） |
| [`launch_pd_decode.sh`](launch_pd_decode.sh) | Node D（`8D`）启动脚本：`TP8 + Attn-DP8 + EP1 + humming @ 0.85` + SM120 Indexer + FP8 `wo_a` + Full Decode Graph + DSpark |
| [`launch_pd_router.sh`](launch_pd_router.sh) | SGLang `1.0.0` 原生 `sgl-router` 启动脚本（使用 `--worker-urls`，可选无分词或挂模型分词器） |

---

## 二、总体架构与参数对齐

两台机器**统一检出 `perf/rtx6000d-v41-rdma` 分支**，仅通过角色脚本分流：

| 节点 | 并行形态 | MoE 后端 & 显存 | 核心特性与选型依据 |
|---|---|---|---|
| **Node P (`8P` Prefill)** | **主推 `cp8`**：`--tp-size 8 --ep-size 1 --enable-prefill-cp --cp-strategy interleave`（`attn_dp=1`） | `MOE_RUNNER_BACKEND=flashinfer_mxfp4`<br>`--mem-fraction-static 0.80` | 1) Stage 1 `1E` (`288→384` pad) + `1C` CUTLASS Prefill 吃满大 M（实测 **+8–20% 吞吐，cold TTFT −11–19%**）；`0.80` 吸收 `cutlass_fused_moe` ~`3.84 GiB` 动态 workspace；<br>2) `CP8 (DP1)` 使 8 卡共享 **1 棵完整 Radix Tree**，长输入并行分片并通过 `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1` 走双 NIC 并行回传 KV。 |
| **Node D (`8D` Decode)** | `--tp-size 8 --attn-dp-size 8 --ep-size 1 --enable-dp-lm-head --enable-dp-attention-local-control-broadcast` | `MOE_RUNNER_BACKEND=humming`<br>`--mem-fraction-static 0.85` | 1) 保留单机已实测最优的 `humming + 0.85 + SM120 Indexer + FP8 wo_a`（`8k c=1` −14.2%、`c=32` −5.6%、`128k c=64` −7.5%，KV 池 **`7.38M tok/rank`**）；<br>2) `--disaggregation-decode-extra-slots 80`、`--enable-decoder-swa-bounded-replay`、Full Decode Graph (`max_bs=64`)。 |
| **Router (`sgl-router`)** | 原生 Rust `sgl-router` | CPU 运行 | 读取 `/server_info` 自动识别 P/D 角色与 Bootstrap 端口；`CP8` 下仅 1 个 Prefill 逻辑池，天然共享前缀。 |

### 两端必须一致的硬性对齐项
1. **Attention / KV Layout**：`--dsv4-attn-backend flashmla`（SM120 下 `auto` 默认相同），且严禁开 `SGLANG_OPT_SM120_DIRECT_SWA_KV=1`。
2. **DSpark 参数一致**：两端同时开 `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`（Decode `cp=1, dcp=1`、`RaggedVerifyMode.STATIC`、`mooncake`）。
3. **机内走 PCIe，机间走 RDMA**：机内保持 `NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=PHB --disable-custom-all-reduce` 防止同机 TP8 AllReduce 绕经 RDMA 交换机；跨机 KV 直传通过 Mooncake (`MOONCAKE_PROTOCOL=rdma`) 与 `--disaggregation-ib-device /etc/sglang/ib_map.json` 完成。

---

## 三、与早期草案 / 旧版模板的 6 处关键纠偏

1. **`sgl-router` 1.0.0 已删除旧 PD 参数**：传入 `--pd-disaggregation`、`--prefill`、`--decode` 会直接在启动期报错退出；必须用 `--worker-urls http://<P_IP>:30000 http://<D_IP>:30001`。
2. **DeepSeek-V4 PD Decode 禁止 `--disaggregation-decode-enable-radix-cache`**：未开启 Unified KV 时启动直接抛 `ValueError`，而 V4.1 本身禁用 Unified KV。
3. **PD Decode 与 Prefill-CP 禁止 `--enable-encoder-swa-bounded-replay`**：`deepseek_v4_hook.py` 会直接拦截报错；仅在 `8D` 保留 `--enable-decoder-swa-bounded-replay`。
4. **`8D` Decode 严禁切 `--ep-size 8` 或 `flashinfer_mxfp4`**：双路 UPI 下 `EP8` AllToAll 慢 86×（`833.7 ms` vs `9.66 ms`），`mxfp4` 在 `c<=8` Decode 反慢且砍掉 65% KV 容量。
5. **Host `512 GiB` 内存禁止首轮照搬 `--hicache-ratio 1.5`**：每台 `512 GiB` 中 `per_node` Engram 占 `~188.8 GiB`、8 worker RSS 占 `~60–75 GiB`；首轮务必不挂 HiCache 跑通 RDMA PD，后续如扩前缀缓存仅允许按余量开 `--hicache-ratio 0.5–0.8`（且 DeepSeek-V4 禁用 `--hicache-size`）。
6. **Mooncake 严禁开 NVLink 自定义内存池**：6000D 无 NVLink，必须 `unset SGLANG_MOONCAKE_CUSTOM_MEM_POOL MC_FORCE_MNNVL`，避免 `Requested address ... not found`。

---

## 四、上机实施步骤（Pre-flight → 启动 → Gate 1–4 验收）

### 第 0 步：在两台问天机同步代码与巡检生成 IB 映射

```bash
# 在 Node P 和 Node D 分别执行：
git fetch fork
git checkout perf/rtx6000d-v41-rdma

# 系统调优 + 检查 GPU/NIC NUMA 拓扑 + 生成 /etc/sglang/ib_map.json
ulimit -l unlimited
echo 0 | sudo tee /proc/sys/kernel/numa_balancing
echo advise | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled
sudo bash scripts/rtx6000d_v41/rdma_preflight.sh --write-map /etc/sglang/ib_map.json
```

> 请检查 `rdma_preflight.sh` 输出：
> 1. **核对 GPU 0–3 / GPU 4–7 与 `mlx5_*` 各自在同一 NUMA 节点**，确认 `/etc/sglang/ib_map.json` 内容准确；
> 2. **若 `ibv_devinfo` 显示 `Ethernet`（RoCEv2）**，从 `show_gids` 找到对应物理网口 IPv4 且 `TYPE == RoCE v2` 的 `INDEX`，并在启动前 `export MC_GID_INDEX=<INDEX>`；
> 3. **双口跨机带宽校验**（`mlx5_0` 与 `mlx5_1` 分别互测）：
>    `ib_write_bw -d mlx5_0 [-x <GID>] -F --report_gbits`（对端加 `<PREFILL_IP>`）；
> 4. **若在 Docker 内运行**，确保带 `--network=host --ipc=host --shm-size=64g --device=/dev/infiniband:/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1:-1`。

### 第 1 步：Gate 1 首次跨机 RDMA + KV Checksum 冒烟（`CHECKSUM=1`）

```bash
# Node P (假设物理 IP 10.0.0.11)
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
PREFILL_IP=10.0.0.11 CHECKSUM=1 \
bash scripts/rtx6000d_v41/launch_pd_prefill.sh

# Node D (假设物理 IP 10.0.0.12)
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
DECODE_IP=10.0.0.12 CHECKSUM=1 \
bash scripts/rtx6000d_v41/launch_pd_decode.sh

# Router 节点（确认两台 /health 均返回 200 后启动）
PREFILL_IP=10.0.0.11 DECODE_IP=10.0.0.12 \
bash scripts/rtx6000d_v41/launch_pd_router.sh
```

验证：
1. `curl -i http://127.0.0.1:8000/readiness` 返回 HTTP 200，`/server_info` 正常；
2. 发 1 条 `temperature=0` 测试请求通过 `:8000`，日志无 Adler-32 checksum mismatch 或 RDMA 建链告警；
3. 两端运行 `watch -n 1 'rdma statistic show'`，确认 **`mlx5_0` 与 `mlx5_1` 双口同步均衡增长**。

> **若 RDMA 驱动尚未就绪需先验证软件调度**：在 `launch_pd_prefill.sh` 与 `launch_pd_decode.sh` 临时传入 `TCP_FALLBACK=1`（内部切 `MOONCAKE_PROTOCOL=tcp MC_FORCE_TCP=1`）隔离驱动问题，排通后再切回 RDMA。

### 第 2 步：Gate 2 正式关闭 Checksum 并过 PPL / 解析门禁

去掉 `CHECKSUM=1` 重启 P/D，经过 `:8000` 验证：
- 3 段代码语料 PPL 相对单机 `prod` 偏差 **≤ ±0.5%**（`cap len: 1.00 = 0`）；
- `DSpark` 接受率、OpenAI `/v1/chat/completions` 与 Claude Code `/v1/messages` 工具调用/thinking 解析正常。
  - 若客户端会频繁调用 Anthropic `/v1/messages/count_tokens`，将 Router 切换为挂载分词器模式：
    `TOKENIZER_MODE=model MODEL_PATH=/data/models/DeepSeek-V4.1-Flash PREFILL_IP=10.0.0.11 DECODE_IP=10.0.0.12 bash scripts/rtx6000d_v41/launch_pd_router.sh`（注意保持与 Worker 一致的 `SGLANG_DEFAULT_THINKING` / `SGLANG_DSV41_REASONING_EFFORT`）。

### 第 3 步：Gate 3 混跑稳态压测与 `dp8` 可选对照
1. **核心优势场景压测**：背景持续运行 `8K c=16..32` Decode 流 + 突发 `64K–128K` 冷 Prefill，对比单机 `prod` 的 Decode **P99 ITL 抖动** 与 `8P` **cold TTFT**。
2. **可选短输入 A/B 对照（仅当业务绝大多数为冷 `8K` 高并发）**：在 Node P 可传 `PREFILL_TOPOLOGY=dp8` 对比 `cp8`（若外层接了带 `X-Data-Parallel-Rank` 的路由器并切到 `PREFILL_DP_AWARE=1`，关注 `FORCE_QUERY_PREFILL_DP_RANK=1` 是否需要打开以兼容 `follow_bootstrap_room`）。

### 第 4 步（可选）：Gate 4 `512 GiB` Host HiCache 扩展
仅当 Gate 1–3 全绿且需要扩大 Prefill 代码库前缀池时，在 Gate 3 满载下观察 `free -g` 余量后启用保守 `HICACHE_RATIO=0.5`（上限建议不超过剩余物理内存的安全水位，`512 GiB` 下切勿用 `1.5`）：

```bash
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash \
PREFILL_IP=10.0.0.11 HICACHE_RATIO=0.5 \
bash scripts/rtx6000d_v41/launch_pd_prefill.sh
```

---

## 五、高可用回滚与已跑检查边界

- **单边硬件故障极速兜底**：在健康节点直接执行单机脚本恢复服务：
  `MODEL_PATH=/data/models/DeepSeek-V4.1-Flash STAGE=prod HOST_RAM_MODE=512g_cpu bash scripts/rtx6000d_v41/launch_v41_rtx6000d.sh`
- **本机 Windows 已完成检查**：
  - `python/sglang/kernels/ops/attention/dsv4/sm120_dsa_indexer.py` 语法解析与 `CP` 激活态回退逻辑检查；
  - `pd_common.sh`、`rdma_preflight.sh`、`launch_pd_prefill.sh`、`launch_pd_decode.sh`、`launch_pd_router.sh` 的 **LF 换行检验**与 `bash -n` 静态语法检查。
- **需在问天双机实机验证边界**：
  - 物理机 `nvidia-smi topo -m` / `show_gids` / `ib_write_bw` 实测映射、RoCEv2/IB GID 连通性、以及跨机 RDMA KV 传输吞吐、`8P (CP8+mxfp4)` 与 `8D (humming+prod)` 联调 PPL 及混跑 TTFT/TPOT 实测数据。
