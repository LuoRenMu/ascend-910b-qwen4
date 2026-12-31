---
name: ascend-vllm-optimization
description: >-
  End-to-end performance optimization playbook for deploying and accelerating large
  MoE/hybrid LLMs (such as Qwen4-35B-A3B, Qwen3-Next, DeepSeek-V3/V4) on Huawei
  Ascend 910B (Atlas A2) NPUs with CANN and vLLM-Ascend. Use this skill when
  optimizing single-card or multi-card Ascend inference throughput, TTFT, TPOT,
  HBM utilization, writing or refactoring AscendC/Triton kernels, eliminating
  PCIe HCCL communication bottlenecks, or running quality-gated benchmarks.
---

# Ascend 910B vLLM-Ascend Optimization Playbook

Use this playbook to systematically optimize LLM inference on Huawei Ascend 910B NPUs (`CANN 9.x` + `vLLM-Ascend`) across **all tasks, batch sizes, and sampling temperatures** without sacrificing output quality.

## Core Principles (Non-Negotiable)

1. **General-Purpose Only**: Never hardcode task-specific shortcuts, prompt-length assumptions, or `M == fixed_size` kernel branches. Every kernel must handle all `M >= 1`, all concurrencies (`C=1..128`), and both greedy (`T=0`) and high-temperature (`T=0.7`) sampling.
2. **Quality Gate First**: Every optimization wave must pass the deterministic semantic quality gate (e.g. 28-case `quality_cases.json`) and verify per-op cosine similarity (`>= 0.9995` for quantized weights) before being accepted.
3. **Measure Cold-HBM Inside NPUGraph**: Never trust warm-L2 eager microbenchmarks. Always benchmark with `torch.npu.config.allow_internal_format = True`, `>= 16` independent layer weights (exceeding L2), inside `torch.npu.NPUGraph()`.
4. **Pure Stock Baseline Only**: Always compare apples-to-apples against the unmodified stock baseline on the exact same prompts, hardware, and NUMA topology.

---

## Step 1: Hardware & Bottleneck Audit (Before Changing Any Code)

Run these diagnostics first to anchor decisions in physics rather than guesswork:

1. **Topology & NUMA Check**:
   - Run `npu-smi info -t topo` and `lscpu` / `numactl -H`.
   - Identify **PHB** (same PCIe root complex / same CPU socket) pairs vs **SYS** (cross-socket) links. Always pin multi-card jobs to NPUs on the **same CPU socket** (`--cpuset-cpus` + `--cpuset-mems` + `taskset`).
2. **Roofline Sanity Check**:
   - Ascend 910B4-1 effective HBM bandwidth is `~1.35 TB/s`. Compute `bytes_read_per_step / 1.35 TB/s` to know the physical latency floor.
   - Check `npu-smi info -t usages -i <id>` under `C=1..64` load: distinguish **HBM-bound** (high HBM BW%), **AIVec-bound** (high AIVec% from small elementwise/dynamic-quant ops), and **Comm/Launch-bound** (low AICore, low AIVec, low HBM BW).
3. **Communication Audit (Multi-Card)**:
   - On PCIe PHB cards (no HCCS), measure `86x dist.all_reduce` in `NPUGraph` (`~4.0ms` at `M=4`, `~9.9ms` at `M=256`). If the model can fit on 1 card via lossless streaming quantization, **Lock-Free Multi-Worker + Least-Inflight Routing** eliminates 100% of inter-card PCIe HCCL tax and DP sync barriers.

---

## Step 2: Architecture & Deployment Selection

| Scenario | Recommended Architecture | Key Lever |
|---|---|---|
| **Single-Card W4A8** (`<= 30 GB` weights) | `TP=1` + `weight_nz_mode=2` + `--async-scheduling` + `FULL_DECODE_ONLY` ACLGraph | 6-wave kernel stack: `W8A8_NZ` Dense/LM-Head + AscendC `flow_v2`/`early_v2` + `fourhead` + `split214` + `join214`. Choose `MTP=3` for low-latency (`C=1..16`) or `MTP=2` for max throughput (`C=64..128`). |
| **Dual-Card BF16 on PCIe PHB** (`70 GB` checkpoint, 2×64GB cards) | **Lock-Free Dual-Card NUMA-0** (`2 × TP=1` workers pinned to disjoint cores on same socket + async Least-Inflight `:8000` router) | Per-layer **Streaming Load-Time Per-Channel `W8A8_NZ`** cuts peak HBM from `61.5 GiB → ~32 GiB`, fitting the 70GB BF16 model per card with 0ms inter-card HCCL and unlocking all single-card fused kernels (`+44%` to `+96%` over stock `TP=2+EP`). |
| **Dual-Card Ultra-Long Context** (`> 128K` single-request KV) | `TP=2 + EP=2` + Load-time `W8A8_NZ` MoE + `multistream_overlap_shared_expert` + `enable_shared_expert_dp` | Doubles per-card KV pool (`17 GiB → 32.1 GiB/card`, >2M KV tokens) while halving MoE HBM traffic (`1.66×` faster MoE at high batch). |

---

## Step 3: Multi-Wave Low-Level Optimization Checklist

Apply in order, verifying quality and throughput after each wave. Detailed code patterns are in [kernel-cookbook.md](./references/kernel-cookbook.md).

1. **Runtime & Layout Hygiene**:
   - Enable `--async-scheduling` and `--additional-config '{"weight_nz_mode": 2}'` (in-place `FRACTAL_NZ` for BF16 weights; remove any duplicate NZ copies).
   - Keep `TASK_QUEUE_ENABLE=1` (never `2` with ACLGraph) and disable `enable_super_kernel` on custom Triton graphs.
   - Strip any debug/trace hooks (`_observe*`, `index_copy_` traces) from `core.py` and `utils.py`.
2. **Eliminate Triton JIT & Prefill Stalls**:
   - Never annotate dynamic batch size `M` as `tl.constexpr` in Triton kernels (e.g., `join214.py`); pass `M` as a runtime scalar to eliminate multi-second TTFT stalls and cut ACLGraph capture time by `3×`.
   - Gate decode-oriented custom MoE kernels with `num_tokens <= 512` so huge Prefill batches (`C=64..128`) do not stall TTFT.
3. **Load-Time / Streaming Lossless `W8A8_NZ` Quantization**:
   - **Large Dense Layers & `lm_head`**: Convert `in_proj_qkvz`, `out_proj`, `o_proj`, and `lm_head` (`cos = 0.99993`) to per-channel `int8` `FRACTAL_NZ` (`npu_format_cast(..., 29)`) + `npu_dynamic_quant` + `npu_quant_matmul`. **Do NOT** W8A8-quantize tiny matrices (e.g., HC `272×8192` or small `shared_expert` when `split214` is active) — dynamic quant overhead makes them slower.
   - **BF16 MoE Experts (`AscendRoutedExperts`)**: Intercept per-layer in `__init__` immediately after `super().__init__()` to replace empty BF16 `w13_weight`/`w2_weight` with `int8` streaming buffers and a chunked `weight_loader`. In `process_weights_after_loading`, transpose + `FRACTAL_NZ` one weight at a time, then route through `QuantType.W8A8` (`npu_moe_init_routing_v2(quant_mode=1)` + `grouped_matmul_swiglu_quant_weight_nz` + INT8 `npu_grouped_matmul`).
4. **AscendC Custom MoE Kernels (W4A8 / Sparse Routing)**:
   - Generalize `GroupedMatmul` (`early_v2`) and `GroupedMatmulSwigluQuantV2` (`flow_v2`) from fixed `m == 32` to all `m > 0`.
   - Use 8-way empty-expert skip (`sz[8]` register cache) and `O(log E)` binary search to eliminate idle loops over empty experts (256 experts with only 8–32 active in low-concurrency decode).
5. **Speculative Decoding (MTP) & Dual-Stream Overlap**:
   - Single-card (`TP=1`): Enable `fourhead` (INT4 Hadamard-rotated shortlist draft head + batched `torch.bmm` rerank), `split214` (padded `1040×2048` NZ dual-stream shared expert), `hc_fused` decomposed NZ mix, `qsa` Triton indexer, and `vote214` fused greedy rejection sampler.
   - Dual-card lock-free: Give each worker its own pre-warmed `/root/.cache` directory (`cache_w0`, `cache_w1`) and disjoint CPU cores (`0-15`, `16-31`) to avoid compile-cache races and L3 thrashing.

---

## Step 4: Verification & Benchmarking Protocol

Before declaring any wave complete:

1. **Startup & Memory Verification**: Confirm zero OOM, `ACL graph replay is active` for both target and draft models, and log `Available KV cache memory`.
2. **Quality Gate**: Run the 28-case `quality_cases.json` suite at `T=0` (`max_tokens=1024`). Verify semantic accuracy (`>= 27/28`, targeting `28/28`).
3. **Full Concurrency Sweep**: Benchmark **6 single-stream tasks** (`Long`, `Bilingual`, `Logic`, `Python`, `CN`, `Plan` at `512 tok, T=0`), **high-temp single-stream** (`T=0.7`), and **concurrency sweep** `C = 2, 4, 8 (T=0 & T=0.7), 16, 32, 64 (, 96, 128)` while sampling `npu-smi info -t usages` (AICore, AIVec, HBM BW).
4. **Pitfall Reference**: If you hit ACLGraph errors, HCCL stalls, OOM during load, or TTFT spikes, consult [pitfalls-and-roofline.md](./references/pitfalls-and-roofline.md).
