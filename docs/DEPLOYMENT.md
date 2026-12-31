# Qwen4-35B-A3B 部署指南（Ascend 910B4-1 单卡 W4A8 + 双卡 BF16）

本指南基于 **华为昇腾 Ascend 910B4-1 (64GB HBM)** + **CANN 9.3.0** + **vLLM-Ascend v0.35.0rc1** 实测环境编写，覆盖 **单卡 `Qwen4-35B-A3B-w4a8`** 与 **双卡同 CPU `Qwen4-35B-A3B-bf16`** 的完整生产部署流程、模式选型、验证方法与排错清单。

---

## 1. 环境要求与硬件拓扑检查

### 1.1 基础软硬件要求
- **NPU**：Huawei Ascend 910B4-1 (64GB HBM/卡) × 1（单卡 W4A8）或 × 2（双卡 BF16，须位于同一 CPU Socket）
- **驱动与容器**：Ascend Driver `25.2.3+`、CANN `9.3.0`、Docker 镜像 `quay.io/ascend/vllm-ascend:v0.35.0rc1`
- **主机内存**：单卡 ≥ 64 GiB RAM；双卡 ≥ 128 GiB RAM（每卡 Engram PLE 主机表占用 ~19.1 GiB）
- **模型目录**：
  - 单卡 W4A8：`/root/models/Qwen4-35B-A3B-w4a8`（~46 GB）
  - 双卡 BF16：`/root/models/Qwen4-35B-A3B-bf16`（~106 GB）

### 1.2 检查 NPU 拓扑与 NUMA 亲和性（必做）

```bash
# 查看 NPU 间互联拓扑，寻找 PHB（同 PCIe 主桥 / 同 CPU Socket）配对
npu-smi info -t topo

# 查看 CPU 核号与 NUMA 节点映射
lscpu | grep -E "NUMA node|Model name"
numactl -H
```

> **典型 4 卡双路鲲鹏 920（64 核）拓扑示例**：
> - **NUMA 0（cores `0-31`）**：挂载 **NPU 3** + **NPU 4**（PHB 直连）→ 推荐用于**双卡 BF16 部署**
> - **NUMA 1（cores `32-63`）**：挂载 **NPU 1**（`cores 32-47`）+ **NPU 2**（`cores 48-63`）→ 推荐用于**单卡 W4A8 部署**
> - **重要**：容器务必只映射实际使用的 `--device=/dev/davinci<N>`，避免多容器并发访问无关卡触发驱动 `-8020` 错误。

---

## 2. 单卡部署：`Qwen4-35B-A3B-w4a8`（1× 910B4-1）

单卡部署集成了 6 波全栈底层优化（原生 `FRACTAL_NZ` + 零 JIT `join214` + 71 层 `W8A8_NZ` Dense/`lm_head` + AscendC `early_v2`/`flow_v2` 全并发跳空专家 + `fourhead` 草稿头粗筛 + `split214` 双流共享专家 + Prefill 门控），提供两种生产档位：

| 档位 | 启动脚本 | 适用场景 | 单流均值 / Logic 峰 | C=64 聚合 / E2E | C=128 聚合 | 质量门禁 |
|---|---|---|---:|---:|---:|---:|
| **低延迟档 (`MTP=3`)** | `deploy/single_card_w4a8/start_mtp3.sh` | 交互式对话、低并发 (`C=1..16`) | **127.6 / 156.5 tok/s** | 2,024.3 / 925.2 | **3,029.0 tok/s** | **28/28** |
| **高吞吐档 (`MTP=2`)** | `deploy/single_card_w4a8/start_mtp2.sh` | 批量推理、中高并发 (`C=8..128`) | 107.2 / 125.8 tok/s | **2,207.8 / 1,442.7** | 2,808.4 (E2E **1,108.8**) | **28/28** |

### 启动命令

```bash
git clone https://github.com/LuoRenMu/ascend-910b-qwen4.git
cd ascend-910b-qwen4

# 档位 A：单卡低延迟档（MTP=3，默认 NPU 1, cores 32-47, 端口 18130）
NPU_ID=1 CPU_CORES=32-47 PORT=18130 MODEL_DIR=/root/models/Qwen4-35B-A3B-w4a8 \
  bash deploy/single_card_w4a8/start_mtp3.sh

# 档位 B：单卡高吞吐档（MTP=2，默认 NPU 2, cores 48-63, 端口 18132）
NPU_ID=2 CPU_CORES=48-63 PORT=18132 MODEL_DIR=/root/models/Qwen4-35B-A3B-w4a8 \
  bash deploy/single_card_w4a8/start_mtp2.sh
```

---

## 3. 双卡部署：`Qwen4-35B-A3B-bf16`（2× 910B4-1 · 同 CPU NUMA 0）

针对 **2× Ascend 910B4-1（无 HCCS、PCIe PHB 直连）** 部署原始 `Qwen4-35B-A3B-bf16`（106 GB）权重，本仓库提供 **重构无锁双卡架构（推荐）** 与 **原版全精度 `TP=2+EP` 基线** 共三种配置：

### 3.1 双卡架构选型对比（同硬件 NPU 3+4 · 同模型 BF16）

| 部署方案 | 启动脚本 | 跨卡通信 | 单流均值 / Logic 峰 | C=4 聚合 / TTFT | C=32 聚合 / E2E | C=64 聚合 / E2E | C=128 聚合 / TTFT | 质量门禁 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **重构无锁低延迟 (`MTP=3`)** ⭐ | `deploy/dual_card_bf16/start_lockfree.sh` | **0 ms** | **137.5 / 166.8** | **491.8 / 1.21s** | **2,086.4 / 1,388.0** | 2,780.4 / 1,409.9 | — | **28/28** |
| **重构无锁高吞吐 (`MTP=2`)** ⭐ | `deploy/dual_card_bf16/start_lockfree_mtp2.sh` | **0 ms** | 114.5 / 132.5 | 381.1 / — | 2,013.7 / 1,366.2 | **3,042.4 / 1,964.5** | **3,475.6 / 2.84s** | **28/28** |
| **原版全精度 (`TP=2+EP`)** | `deploy/dual_card_bf16/start.sh` | 86 次/步 HCCL (4–10ms) | 88.8 / 110.2 | 237.9 / 12.83s | 1,316.0 / 575.4 | 1,955.0 / 1,381.4 | 不支持 *(64 槽上限)* | 28/28 |

> **选型建议**：
> - **日常对话 / 低延迟优先 (`C=1..32`)**：选 **`start_lockfree.sh` (`MTP=3`)**，单流高达 `137.5 tok/s`（Logic 峰 `166.8 tok/s`，高温 `T=0.7` `128.9 tok/s`）。
> - **高并发批处理 (`C=64..128`)**：选 **`start_lockfree_mtp2.sh` (`MTP=2`)**，`C=64` 达 `3,042.4 tok/s`（E2E `1,964.5`），`C=128` 达 **`3,475.6 tok/s`** 且首字仅 `2.84s`。
> - **零量化对照 / 单请求超长上下文 (>128K)**：选原版 **`start.sh` (`TP=2+EP`)**。

---

### 3.2 方案 A：重构无锁双卡部署（推荐）

#### 核心架构原理
1. **流式加载期逐层 Per-Channel `W8A8_NZ`（`patches/vllm_ascend/routed_experts.py`）**：
   - 在 `AscendRoutedExperts.__init__` 逐层构造后立即释放空 BF16 权重并分配 `int8` 流式缓冲区，按 32 专家分块实时计算 per-channel scale（余弦相似度 `0.99967`），峰值显存从 `61.5 GiB` 降至 `~32 GiB`，**无需离线转换即可在单张 64GB 910B4 上零 OOM 加载完整 70GB BF16 模型**，每卡留出 `12.99 GiB` KV 缓存（双卡合计 **86.7 万 Token**）。
2. **NUMA 0 核隔离无锁双 Worker + 零通信**：
   - `qwen4-bf16-w0`：绑定 **NPU 3** + **NUMA 0 cores `0-15`**，监听 `127.0.0.1:8001`，独占编译缓存 `cache_w0`
   - `qwen4-bf16-w1`：绑定 **NPU 4** + **NUMA 0 cores `16-31`**，监听 `127.0.0.1:8002`，独占编译缓存 `cache_w1`
   - 彻底消除 910B4 PHB 每步 86 次 PCIe HCCL AllReduce 与 vLLM DP 同步屏障，并完整解锁 `fourhead`、`split214`、`guarded214` (`M=3/M=4`)、原生零 `cumsum` 路径、`join214`、`hc_fused`、`qsa`、`vote214` 及 80L Dense/`lm_head` `W8A8_NZ`。
3. **Least-Inflight 异步流式路由代理（`deploy/dual_card_bf16/router.py`）**：
   - 容器 `qwen4-bf16-router` 统一监听 `0.0.0.0:8000`，按实时最小在途请求数分发至 `:8001` / `:8002`，零缓冲透传 SSE 流式响应。

#### 一键启动步骤

```bash
cd ascend-910b-qwen4

# 方式 1：启动双卡无锁低延迟档（MTP=3，单流 137.5 tok/s，C=32 2,086 tok/s）
bash deploy/dual_card_bf16/start_lockfree.sh

# 方式 2：启动双卡无锁高吞吐档（MTP=2，C=64 3,042 tok/s，C=128 3,475.6 tok/s）
bash deploy/dual_card_bf16/start_lockfree_mtp2.sh
```

> **提示**：
> - 脚本默认会在 NPU 3 & NPU 4 并行拉起 `qwen4-bf16-w0`、`qwen4-bf16-w1`，等待两路 `/health` 就绪后自动拉起 `qwen4-bf16-router`（`0.0.0.0:8000`）。
> - 首次冷启动因需编译 CANN C++ 扩展与捕获 ACLGraph 约耗时 8–10 分钟；缓存落盘后热重启仅需 ~5 分钟。
> - `MTP=3` 与 `MTP=2` 两种模式可直接互相切换（脚本会自动清理旧容器）。

---

### 3.3 方案 B：原版全精度 `TP=2 + EP` 部署（基线对照）

```bash
cd ascend-910b-qwen4

# 默认绑定 NPU 3 + NPU 4，同 CPU 0 / NUMA 0（cores 0-31），端口 8000
# 启用 weight_nz_mode=2、--async-scheduling、HCCL_INTRA_PCIE_ENABLE=1
bash deploy/dual_card_bf16/start.sh
```

---

## 4. 服务验收与性能压测

### 4.1 健康检查与 OpenAI API 验收

```bash
# 1. 健康检查
curl -sf http://127.0.0.1:8000/health && echo "OK"

# 2. 查看在线模型名
curl -s http://127.0.0.1:8000/v1/models

# 3. 流式对话验证（支持模型名 qwen4-bf16 / Qwen4-35B-A3B-bf16）
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-bf16",
    "messages": [{"role": "user", "content": "用一句话介绍昇腾 NPU 的 FRACTAL_NZ 格式优势"}],
    "max_tokens": 128,
    "temperature": 0.0,
    "stream": true
  }'
```

### 4.2 吞吐压测与 28 题质量门禁

```bash
# 单卡 W4A8 压测与 28 题质量门禁
python3 benchmarks/bench_v2.py custom_run
python3 benchmarks/verify_all.py

# 查看双卡实时硬件利用率（AICore / AIVec / HBM 带宽）
npu-smi info -t usages -i 3
npu-smi info -t usages -i 4
```

---

## 5. 运维管理与常见排错

### 5.1 停止 / 重启服务
```bash
# 停止双卡无锁服务（含路由）
docker rm -f qwen4-bf16-router qwen4-bf16-w0 qwen4-bf16-w1

# 停止原版双卡 TP=2 服务
docker rm -f vllm-ascend-qwen4-bf16-tp2

# 查看容器状态与日志
docker ps --format "table {{.Names}}\t{{.Status}}"
docker logs --tail 50 qwen4-bf16-w0
```

### 5.2 常见问题速查
| 现象 | 原因 | 解决方法 |
|---|---|---|
| 多容器启动报驱动 `-8020` | 容器映射了未分配给它的 `/dev/davinci*` 设备 | 严格只传入本容器独占的 `--device=/dev/davinci<N>` 与对应 `ASCEND_VISIBLE_DEVICES` |
| ACLGraph 捕获报错 `Do not support TASK_QUEUE_ENABLE = 2` | `TASK_QUEUE_ENABLE=2` 与图捕获冲突 | 保持 `comm.sh` 中 `TASK_QUEUE_ENABLE=1` |
| `enable_super_kernel` 报 `AclskOptimize 500001` | 超级算子优化器不兼容 Qwen4 多流自定义 Triton 图 | 切勿开启 `enable_super_kernel` 或 `enable_static_kernel` |
| 双卡并发启动编译缓存冲突 | 两个 Worker 挂载了同一 `/root/.cache` 目录 | 确保 `qwen4-bf16-w0` 与 `qwen4-bf16-w1` 分别挂载独立的 `cache_w0` 与 `cache_w1` |
| `C=2` 在内置 `--data-parallel-size 2` 下退化到单卡速度 | vLLM 内置 MoE DP 存在步级同步屏障与突发路由偏斜 | 使用本指南推荐的无锁双 Worker + `router.py` 方案 |
