# Ascend 910B4-1 · Qwen4-35B-A3B 全栈通用推理优化

面向 **华为昇腾 Ascend 910B4-1 (64GB HBM)** + **CANN 9.3.0** + **vLLM-Ascend v0.35.0rc1** 的 `Qwen4-35B-A3B` 全栈底层优化工程与实测代码库。所有优化均为**零任务特化、全并发、全温度通用**的算子与运行时改进，并在 28 题跨类别质量门禁下保持 **28/28 (100%) 无损通过**。

![Qwen4-35B-A3B Six-Wave Editorial Benchmark Report](docs/assets/qwen4_opt_v6_editorial.png)

---

## 核心实测成果（1× Ascend 910B4-1 64GB）

| 指标 / 并发档位 | 纯原版无补丁 (`Stock Original`) | **优化版 (`MTP=3` 低延迟)** | **优化版 (`MTP=2` 高吞吐)** | 较纯原版实测提速 |
|---|---:|---:|---:|---|
| **单流 6 场景均值 (T=0)** | 84.5 tok/s *(TPOT 11.93ms)* | **127.6 tok/s** | 107.2 tok/s | **+51.0% (1.51×)** |
| **单流 Logic 峰值 Decode** | 100.4 tok/s *(TPOT 9.96ms)* | **156.5 tok/s** *(TPOT 6.39ms)* | 125.8 tok/s | **+55.8% (1.56×)** |
| **单流高温采样 (T=0.7)** | 77.7 tok/s *(TPOT 12.88ms)* | **108.4 tok/s** | 98.8 tok/s | **+39.6% (1.40×)** |
| **C=2 聚合解码 / 单路** | 159.5 tok/s (79.8/路) | **210.0 tok/s (105.0/路)** | 169.4 tok/s | **+31.6%** |
| **C=4 聚合解码 / 单路** | 283.8 tok/s (70.9/路) | **374.8 tok/s (93.7/路)** | 330.7 tok/s | **+32.1%** |
| **C=8 聚合解码 (T=0)** | 480.3 tok/s (60.0/路) | 610.1 tok/s (76.3/路) | **616.9 tok/s (77.1/路)** | **+28.4%** |
| **C=8 高温采样 (T=0.7)** | 455.8 tok/s (E2E 313.2) | 550.9 tok/s (E2E 398.6) | **583.5 tok/s (E2E 419.4)** | **+28.0% (+33.9% E2E)** |
| **C=16 聚合解码 / E2E** | 859.7 tok/s (E2E 555.3) | 994.3 tok/s (62.1/路) | **1,072.1 tok/s (E2E 748.5)** | **+24.7% (+34.8% E2E)** |
| **C=32 聚合解码 / E2E** | 1,241.7 tok/s (E2E 847.3) | 1,383.0 tok/s (E2E 948.3) | **1,500.5 tok/s (E2E 1,026.4)** | **+20.8% (+21.1% E2E)** |
| **C=64 聚合解码 / E2E** | 1,648.8 tok/s (E2E 819.1) | 2,024.3 tok/s (E2E 925.2) | **2,207.8 tok/s (E2E 1,442.7)** | **+33.9% (+76.1% E2E!)** |
| **C=96 聚合解码 / E2E** | 2,181.9 tok/s (E2E 873.5) | 2,497.9 tok/s (E2E 986.5) | **2,927.1 tok/s (E2E 1,187.9)** | **+34.2% (+36.0% E2E)** |
| **C=128 聚合解码 / E2E** | 2,386.6 tok/s (E2E 686.8 · TTFT 16.3s) | **3,029.0 tok/s** (E2E 859.5) | 2,808.4 tok/s (**E2E 1,108.8** · TTFT **4.28s**) | **+26.9% (+61.4% E2E · 3.8× TTFT)** |
| **质量门禁 (`quality_cases.json`)** | 16/28 严格字面 | **28 / 28 (100% 语义通过)** | **28 / 28 (100% 语义通过)** | **零质量损失** |

> 附：本仓库同时提供 **2× Ascend 910B4-1 同 CPU（NUMA 0 · PHB 直连）`Qwen4-35B-A3B-bf16` 双卡底层重构方案**（详见下方双卡对比与 `deploy/dual_card_bf16/`）。

---

## 核心实测成果（2× Ascend 910B4-1 64GB · 同 CPU NUMA 0 · `Qwen4-35B-A3B-bf16`）

![Qwen4-35B-A3B-bf16 Dual-Card Lock-Free Benchmark Report](docs/assets/qwen4_dual_bf16_opt_report.png)

在无高速 HCCS、仅 PCIe PHB 互联的 2× 910B4-1（NPU 3 + NPU 4，同属 CPU Socket 0 / NUMA 0）上，通过 **流式加载期逐层 Per-Channel `W8A8_NZ` 量化**、**NUMA 0 核隔离无锁双 Worker + Least-Inflight 路由**、**泛化 `guarded214` 单核融合路由 (`M=3/M=4`)** 及 **原生零 `cumsum` 路径**，彻底消除 `TP=2` 每步 86 次 HCCL AllReduce（4.0–9.9 ms/step）与 DP 同步屏障：

| 指标 / 并发档位 | 原版双卡 BF16 (`TP=2+EP`) | **重构无锁双卡 (`MTP=3` 低延迟)** | **重构无锁双卡 (`MTP=2` 高吞吐)** | 最佳较原版实测提速 |
|---|---:|---:|---:|---|
| **单流 6 场景均值 (T=0)** | 88.8 tok/s | **137.5 tok/s** | 114.5 tok/s | **+54.9% (1.55×)** |
| **单流 Logic 峰值 Decode** | 110.2 tok/s *(9.08ms)* | **166.8 tok/s** *(TPOT 6.00ms)* | 132.5 tok/s | **+51.4%** |
| **单流高温采样 (T=0.7)** | 72.7 tok/s *(13.76ms)* | **128.9 tok/s** *(TPOT 7.76ms)* | 101.5 tok/s | **+77.4%** |
| **C=2 聚合解码 / 单路** | 149.8 tok/s (74.9/路) | **278.8 tok/s (139.4/路)** | 228.1 tok/s | **+86.1%** |
| **C=4 聚合解码 / E2E / TTFT** | 237.9 / 60.8 / 12.83s | **491.8 / 283.8 / 1.21s** | 381.1 tok/s | **2.07× / 4.67× E2E / 10.6× TTFT** |
| **C=8 聚合解码 (T=0 / T=0.7)** | 505.3 / 466.7 tok/s | **858.2 / 772.9 tok/s** | 688.6 / 630.9 | **+69.8% / +65.6%** |
| **C=16 聚合解码 / E2E** | 834.5 / 535.4 tok/s | **1,341.1 / 893.7 tok/s** | 1,289.1 / 890.6 | **+60.7% (+66.9% E2E)** |
| **C=32 聚合解码 / E2E** | 1,316.0 / 575.4 tok/s | **2,086.4 / 1,388.0 tok/s** | 2,013.7 / 1,366.2 | **+58.5% (+141.2% E2E)** |
| **C=64 聚合解码 / E2E** | 1,955.0 / 1,381.4 tok/s | 2,780.4 / 1,409.9 tok/s | **3,042.4 / 1,964.5 tok/s** | **+55.6% (+42.2% E2E)** |
| **C=96 聚合解码 / TTFT** | 不支持 *(上限 64 槽)* | — | **3,205.6 tok/s** *(TTFT 2.56s)* | **+64.0%** |
| **C=128 聚合解码 / TTFT** | 不支持 *(上限 64 槽)* | — | **3,475.6 tok/s** *(TTFT 2.84s)* | **+77.8%** |
| **双卡算力峰值 (`npu-smi`)** | AIC 36% · AIV 62% · HBM 41% | AIC 52% · AIV 70% · HBM 50% | **AIC 52% · AIV 70% · HBM 51%** | **全面拉升** |
| **质量门禁 (`quality_cases.json`)** | 28 / 28 | **28 / 28 (100% PASS)** | **28 / 28 (100% PASS)** | **零质量损失** |

---

## 目录结构

```text
ascend-910b-qwen4/
├── README.md                                  # 项目总览与快速上手指南
├── docs/
│   ├── DEPLOYMENT.md                          # 单卡 W4A8 + 双卡 BF16 完整部署、调优与排错指南
│   ├── BENCHMARK_REPORT.md                    # 完整六波演进、双卡重构对比、Roofline 与质量门禁实测报告
│   └── assets/                                # 高清实测报告图（PNG @2x）
├── deploy/
│   ├── single_card_w4a8/                      # 单卡 W4A8 优化部署脚本（支持 MTP-3 / MTP-2 双模）
│   │   ├── comm.sh                            # Ascend 运行时与 HCCL/PCIE 环境变量
│   │   ├── serve_mtp3.sh / start_mtp3.sh      # 低并发极速模式（默认 NPU 1, :18130）
│   │   └── serve_mtp2.sh / start_mtp2.sh      # 高并发高吞吐模式（默认 NPU 2, :18132）
│   └── dual_card_bf16/                        # 双卡同 CPU BF16 部署脚本（默认 NPU 3+4, NUMA 0, :8000）
│       ├── comm.sh                            # Ascend / HCCL 环境变量
│       ├── router.py                          # 零缓冲 Least-Inflight 异步流式路由代理（:8000 -> :8001/:8002）
│       ├── serve_worker.sh / start_lockfree.sh      # 重构无锁双卡低延迟档（MTP-3, 单流 137.5, Logic 166.8）
│       ├── serve_worker_mtp2.sh / start_lockfree_mtp2.sh # 重构无锁双卡高吞吐档（MTP-2, C=64 3,042, C=128 3,476）
│       └── serve.sh / start.sh                # 原版全精度 TP=2+EP 基线部署脚本
├── kernels/
│   ├── grouped_matmul_v2/                     # AscendC GroupedMatmul（early_v2：全并发 + sz[8] 寄存器缓存）
│   └── grouped_matmul_swiglu_quant_v2/        # AscendC GroupedMatmulSwigluQuantV2（flow_v2：全并发 8-way skip + 二分）
├── patches/
│   ├── vllm/                                  # 挂载至 /vllm-workspace/vllm/... 的通用底层补丁
│   └── vllm_ascend/                           # 挂载至 /vllm-workspace/vllm-ascend/... 的算子与模型补丁
└── benchmarks/
    ├── bench_v2.py                            # 单流 6 场景 + 高温采样 + C=2~32 并发压测脚本（仅依赖 Python 标准库）
    ├── verify_all.py                          # 28 题质量门禁 + C=4~64 热态并发压测脚本
    ├── quality_cases.json                     # 6 大类 28 题质量验证题集
    └── results/                               # 各波原始实测 JSON 数据
```

---

## 六波核心通用优化清单

1. **Wave 1 · 全量原生 `FRACTAL_NZ` 与全并发泛化**
   - 启用 `weight_nz_mode: 2`，原地转换全模型 BF16 线性层为 `FRACTAL_NZ`，移除 `linear.py` 冗余双份权重拷贝（释放 **2+ GiB HBM**）。
   - 将 `split214.py`/`shared_experts.py`（`1040×2048` 补齐 NZ 双流重叠）、`hook214.py`/`join214.py`、`fourhead.py`/`speculator.py`（`torch.bmm` 批量精排）全部解除 `batch=1` 限制，开启 `--async-scheduling` 并清理测试残留。
2. **Wave 2 · 零 JIT `join214` + AscendC `GroupedMatmul` 重写 (`early_v2`)**
   - 将 `join214.py` 的 `M: tl.constexpr` 改为运行时标量，消除不同 Prefill 长度反复触发的 3.4s Triton JIT 抖动（TTFT 3.41s → **0.52s**，图捕获 151s → **47s**）。
   - 重写并编译 AscendC `GroupedMatmul`（`early_v2`）：去除 `m == 32` 限制泛化至全并发 `m > 0`，引入 `sz[8]` 寄存器缓存使活跃专家 GM 标量读减半。
3. **Wave 3 · 70 个稠密 BF16 线性层动态 `W8A8_NZ`**
   - 在 `linear.py` 中对 30× GDN `in_proj_qkvz` + 30× GDN `out_proj` + 10× Full-Attn `o_proj` 加载期原地转为 per-channel INT8 `FRACTAL_NZ` + 动态激活量化（余弦相似度 **0.99993**），冷 HBM 流量减半并再释放 ~1.03 GiB HBM。
4. **Wave 4 · Target `lm_head` 动态 `W8A8_NZ` + 消除 MTP `TextGatedResidual`**
   - 在 `model.py` 对 `248320×2048` Target `lm_head` 启用动态 `W8A8_NZ`（ACLGraph 冷 HBM 实测提速 **2.07×–2.13×**）。
   - 在 `hc_fused.py` 解除 MTP / Layer-0 作用域限制，消除每步剩余 7 次 `TextGatedResidual`。
5. **Wave 5 · AscendC `GroupedMatmulSwigluQuantV2` 重写 (`flow_v2`) + 全并发累积路由**
   - 重写并编译 AscendC `GroupedMatmulSwigluQuantV2`（`flow_v2/patch_flow_v2.py`）：将 `pipeline.h`、`mid.h`（8-way 空专家跳跃）与 `post.h`（O(log 256) 二分查找）泛化至全并发 `M > 0`，保留 `M == 32` AIC/AIV 重叠路径。
   - 在 `guarded214.py` 新增 1-block Triton `diff256`，在 `token_dispatcher.py` 为全并发同时供给累积 `ends`（给 `flow_v2` GMM1）与 `counts`（给 `early_v2` GMM2）。
6. **Wave 6 · 超大 Prefill 门控 + 双模配置 (`MTP=3` / `MTP=2`)**
   - 在 `token_dispatcher.py` 加入 `num_tokens <= 512` 门控（全 Decode 走 `flow_v2`，超大 Prefill 走原厂路径，彻底修复 `C=64` 首字排队抖动：30.6s → **3.68s**）。
   - 完成 `MTP=3`（低并发极速）与 `MTP=2`（高并发高吞吐）A/B 实测对照。

---

## 快速上手

### 环境要求
- **硬件**：Huawei Ascend 910B4-1 (64GB HBM) × 1（W4A8 单卡）或 × 2 同 CPU（BF16 双卡）
- **驱动与容器**：Ascend Driver `25.2.3+`、CANN `9.3.0`、Docker 镜像 `quay.io/ascend/vllm-ascend:v0.35.0rc1`
- **模型路径**：默认 `/root/models/Qwen4-35B-A3B-w4a8`（可通过环境变量 `MODEL_DIR` 覆盖）

### 1. 启动单卡 W4A8 优化服务

```bash
git clone https://github.com/LuoRenMu/ascend-910b-qwen4.git
cd ascend-910b-qwen4

# 方式 A：低并发极速模式（MTP-3，单流 Logic 156.5 tok/s，C=128 3,029 tok/s）
NPU_ID=1 CPU_CORES=32-47 PORT=18130 MODEL_DIR=/root/models/Qwen4-35B-A3B-w4a8 \
  bash deploy/single_card_w4a8/start_mtp3.sh

# 方式 B：高并发生产模式（MTP-2，C=16 1,072 tok/s，C=64 E2E 1,443 tok/s，HBM 峰 45%）
NPU_ID=2 CPU_CORES=48-63 PORT=18132 MODEL_DIR=/root/models/Qwen4-35B-A3B-w4a8 \
  bash deploy/single_card_w4a8/start_mtp2.sh
```

> 提示：请先运行 `npu-smi info -t topo` 确认所用 `NPU_ID` 对应的本地 NUMA `CPU_CORES`。

### 2. 启动双卡同 CPU (`Qwen4-35B-A3B-bf16`) 优化服务

```bash
# 推荐 A：重构无锁双卡低延迟档（MTP-3, NPU 3 cores 0-15 + NPU 4 cores 16-31, 统一入口 :8000）
# 实测单流 137.5 tok/s（Logic 166.8），C=32 聚合 2,086 tok/s，28/28 PASS
bash deploy/dual_card_bf16/start_lockfree.sh

# 推荐 B：重构无锁双卡高吞吐档（MTP-2, 128 并发槽，C=64 3,042 tok/s，C=128 3,475.6 tok/s，28/28 PASS）
bash deploy/dual_card_bf16/start_lockfree_mtp2.sh

# 基线对照：原版全精度 TP=2+EP 部署（NPU 3+4, NUMA 0, 端口 8000）
bash deploy/dual_card_bf16/start.sh
```

### 3. 运行性能压测与 28 题质量门禁

```bash
# 单流 6 场景 + 高温采样 (T=0.7) + C=2~32 并发压测
python3 benchmarks/bench_v2.py custom_run

# 28 题无损质量门禁 + C=4~64 热态并发实测
python3 benchmarks/verify_all.py
```

---

## 详细文档与测试报告

- **完整部署与运维指南（单卡 W4A8 + 双卡 BF16）**：[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- **六波演进、双卡重构对比与 Roofline 实测报告**：[docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)
