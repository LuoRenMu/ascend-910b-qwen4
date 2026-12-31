# Ascend 910B Kernel & Architecture Cookbook

Battle-tested implementation patterns proven on **Ascend 910B4-1 (64GB HBM, CANN 9.3.0, vLLM-Ascend v0.35.0rc1)** for Qwen4-35B-A3B.

---

## 1. Streaming Load-Time Per-Channel `W8A8_NZ` for BF16 MoE

**Problem**: A 35B BF16 MoE checkpoint holds ~61.5 GiB of routed expert weights, which OOMs a single 64 GiB 910B4 during `AscendRoutedExperts.__init__` before `process_weights_after_loading` ever runs.

**Key Discovery**: `AscendRoutedExperts.__init__` calls `super().__init__()` (allocating upstream BF16 `w13_weight` / `w2_weight` for the layer) *before* replacing `quant_method` with `AscendUnquantizedFusedMoEMethod`.

**Solution**:
1. Inside `AscendRoutedExperts.__init__`, immediately after `self._replace_quant_method(AscendUnquantizedFusedMoEMethod(self.moe_config))`, free the empty BF16 `w13_weight`/`w2_weight` of that layer and register `torch.int8` parameters + `_w8a8_w13_scale` (`float32`) / `_w8a8_w2_scale` (`bfloat16`) buffers.
2. Attach a chunked `weight_loader` that quantizes incoming BF16 slices in chunks of 32 experts on NPU (peak temp buffer ~134 MB):
   ```python
   wf = w_bf16.to(device=dev, dtype=torch.float32)
   sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
   qi8 = (wf / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
   ```
3. In `process_weights_after_loading`, transpose and `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` (`29`) **one weight at a time**, freeing the ND buffer before converting the next.
4. Set `supports_fused_activation -> activation == MoEActivation.SILU` and pass `quant_type=QuantType.W8A8` in `apply()` so `token_dispatcher` fuses routing + dynamic activation quantization (`npu_moe_init_routing_v2(quant_mode=1)`).
5. In `apply_gmm1_act_quant`, call `torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz` with `cumsum_group_list(..., 0)`; in `apply_gmm2`, call `torch_npu.npu_grouped_matmul` with `scale=[w2_scale]`, `per_token_scale=[act_out_scale]`, `output_dtype=torch.bfloat16`.

**Measured Result**: Cosine similarity `0.99967`; 40-layer cold-HBM MoE `1.52×–1.69×` faster at `M_tok >= 16`; cuts peak HBM from `61.5 GiB → ~32 GiB`.

---

## 2. Selective Load-Time `W8A8_NZ` for Dense & `lm_head`

- **Apply to**: Large cold-HBM BF16 layers (`linear_attn.in_proj_qkvz`, `linear_attn.out_proj`, `self_attn.o_proj`, and `lm_head` `248320×2048` or TP-sharded `124160×2048`).
- **Custom Op Wrapper** (`linear.py`):
  ```python
  def _qwen4_w8a8_mm(x: torch.Tensor, w_nz: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
      xq, xscale = torch_npu.npu_dynamic_quant(x)
      return torch_npu.npu_quant_matmul(
          xq, w_nz, w_scale,
          pertoken_scale=xscale,
          output_dtype=torch.bfloat16,
      )
  ```
- **TP >= 1 `lm_head` (`model.py`)**: Compute local W8A8_NZ logits, then if `tp_size > 1`, call `self.logits_processor._gather_logits(logits)[..., :org_vocab_size]`.
- **Skip on**: Small matrices (Hyper-Connection `272×8192` / `8192×256` where `W8A8_NZ` is **2.5× slower** than `BF16_NZ`, and `shared_expert` when `split214` padded NZ dual-stream is active).

---

## 3. Lock-Free Dual-Card NUMA-0 Architecture (PCIe PHB)

**Why**: On 2× Ascend 910B4-1 connected via PCIe PHB (no HCCS):
- `TP=2 + EP=2` pays `86x` HCCL AllReduce per decode step (`3.95 ms` at `M=4`, `9.86 ms` at `M=256`).
- vLLM's built-in `--data-parallel-size 2` on MoE still enforces step-level DP wave sync barriers and can skew burst traffic onto one rank (`C=2` collapses to single-card speed with 10s stalls).

**Solution**:
1. Launch two independent `TP=1` worker containers on the **same CPU socket (NUMA 0)**:
   - Worker 0 (`:8001`): `NPU 3`, `--cpuset-cpus=0-15 --cpuset-mems=0`, isolated `cache_w0`
   - Worker 1 (`:8002`): `NPU 4`, `--cpuset-cpus=16-31 --cpuset-mems=0`, isolated `cache_w1`
2. Front both with a lightweight `asyncio` **Least-Inflight** streaming TCP/HTTP proxy container (`:8000`, `FIRST_COMPLETED` on response EOF so HTTP/1.1 keep-alive never hangs).
3. **Result**: `0.0 ms` cross-card communication, full activation of single-card `fourhead` + `split214` + `join214` + `qsa`, and **+44% to +96% throughput gain** across `C=1..64` over stock `TP=2+EP`.

---

## 4. AscendC Custom MoE Kernel Generalization (`early_v2` & `flow_v2`)

When optimizing W4A8 MoE on 910B4 (`E=256` experts):
- **`GroupedMatmul` (`early_v2`)**: Remove `m == 32` hardcoding -> generalize to all `m > 0` (`totalRows = 2 * m`), add `sz[8]` register cache to halve active-expert GM scalar reads.
- **`GroupedMatmulSwigluQuantV2` (`flow_v2`)**: Generalize `pipeline.h`, `mid.h` (8-way empty-expert skip), and `post.h` (`O(log 256)` binary search) to all `M > 0`, preserving `M == 32` AIC/AIV overlap.
- **Prefill Gate (`token_dispatcher.py`)**: Gate custom decode-oriented `flow_v2` with `num_tokens <= 512` (fixes `C=64` huge-Prefill TTFT `30.6s → 3.68s`).
- **1-Block Triton `diff256`**: Convert cumulative `group_list` (`groupListType=0` for `flow_v2`) to counts (`groupListType=1` for `early_v2`) in a single Triton block with zero host sync.
