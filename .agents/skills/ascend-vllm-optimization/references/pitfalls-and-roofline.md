# Ascend 910B Roofline & Proven Pitfalls

## 1. Hardware Roofline Reference (Ascend 910B4-1, 64 GB HBM)

- **Effective HBM Bandwidth**: `~1.35 TB/s` per card.
- **Single-Stream Physical Floor (Qwen4-35B-A3B)**:
  - Before Dense/LM-Head W8A8: `~6.8 GB/step` → `~5.0 ms` floor.
  - After 71L W8A8: `~5.1 GB/step` → `~3.8 ms` floor (plus GDN/QSA/MTP fixed latency → `~20 ms/step` real-world with `MTP=3`, achieving `127–156 tok/s` single-stream and `3,029 tok/s` at `C=128` on 1 card W4A8).
- **2-Card PHB HCCL AllReduce Floor (NPU 3 ↔ NPU 4, NUMA 0)**:
  - `M=4` (16 KB): `46.0 us/op` (`3.95 ms` per 86-op step in NPUGraph; `11.84 ms` eager)
  - `M=16` (64 KB): `49.7 us/op` (`4.28 ms` per 86-op step)
  - `M=64` (256 KB): `62.2 us/op` (`5.35 ms` per 86-op step)
  - `M=256` (1024 KB): `114.6 us/op` (`9.86 ms` per 86-op step)
  - `HCCL_INTRA_PCIE_ENABLE=1` + `HCCL_OP_EXPANSION_MODE=AIV` is marginally best in Graph mode.

---

## 2. Proven Pitfalls & Exact Fixes

| Pitfall | Symptom | Root Cause | Exact Fix |
|---|---|---|---|
| `TASK_QUEUE_ENABLE=2` + ACLGraph | `RuntimeError: Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture` | CANN graph capture requires task queue level 1 | Always pin `TASK_QUEUE_ENABLE=1`. |
| `enable_super_kernel: true` | `AclskOptimize error code 500001` after compiling 96+ static kernels | Super-kernel optimizer rejects multi-stream custom Triton graphs | Keep `enable_super_kernel` and `enable_static_kernel` disabled. |
| `M: tl.constexpr` in Triton kernels | `3.4s` TTFT spikes on every new prompt length; `151s` ACLGraph capture | Triton recompiles kernel for every distinct `M` | Change `M` to a runtime `int` scalar (`TTFT 3.41s → 0.52s`, capture `151s → 47s`). |
| Decode-tuned MoE kernel on huge Prefill | `C=64` TTFT spikes to `19s–30.6s` | Sparse-decode `mid.h` loops / JIT stall on `~1,600+` prefill tokens | Gate decode-oriented MoE path with `num_tokens <= 512` (`30.6s → 3.68s`). |
| `W8A8_NZ` on tiny matrices | `2.5×` regression (`1.17–1.58ms` vs `0.55–0.61ms` BF16_NZ) | `npu_dynamic_quant` launch + AIVec overhead exceeds saved HBM bytes | Only apply `W8A8_NZ` to large matrices (`>= 2048×2048`); keep HC (`272×8192`) and `split214` in `BF16_NZ`. |
| `fourhead` on `TP > 1` | `AssertionError: draft_head.tp_size == 1` at startup | Single-card INT4 Hadamard shortlist assumes unsharded vocab `248320` | Guard with `if getattr(draft_head, "tp_size", 1) != 1: return`. |
| `AscendRoutedExperts` OOM on 1-card 70GB BF16 | `torch.OutOfMemoryError` in upstream `create_weights` | `super().__init__()` allocates BF16 weights *before* `AscendUnquantizedFusedMoEMethod` is installed | Replace `w13_weight`/`w2_weight` with `int8` streaming buffers right inside `AscendRoutedExperts.__init__` after `super().__init__()`. |
| vLLM internal `--data-parallel-size 2` on MoE | `C=2` drops to 1-card speed (`104 tok/s`) with `10.5s` TTFT stall | Internal DP wave sync barrier & burst routing skew | Use 2 independent `TP=1` workers + lock-free Least-Inflight async router. |
| Standalone microbenchmark L2 bias | Fake `3×` speedups that vanish end-to-end | Reusing 1 weight matrix stays in L2 cache; `allow_internal_format=False` | Set `torch.npu.config.allow_internal_format = True`, allocate `>= 16` independent layers, and time inside `torch.npu.NPUGraph()`. |
| Shared `/root/.cache` across parallel workers | Random Triton/Ninja build corruption or hangs on cold boot | Two containers writing the same compile cache simultaneously | Mount dedicated `cache_w0` and `cache_w1` per worker. |
| Async proxy HTTP/1.1 keep-alive hang | `urllib` hangs until timeout on streaming SSE | Waiting for `ALL_COMPLETED` keeps connection open after server EOF | Wait for `FIRST_COMPLETED`, drain server response (`t2`), then cancel `t1` and close. |
