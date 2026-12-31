"""Overlap the BF16 NZ joint shared-expert projection with routed W4A8 MoE for ALL batch sizes."""
import torch
from torch.nn import functional as F

_first214 = False

def fork214(runner, prepared, source, submitted, latent_width, defer):
    global _first214
    sh = runner.ascend_shared_experts
    if (submitted is not None or latent_width is not None or defer or sh.multistream_overlap
            or source.ndim != 2 or source.shape[0] < 1 or source.shape[1] != 2048
            or prepared.hidden_states is not source or prepared.is_gathered
            or source.dtype != torch.bfloat16 or source.device.type != 'npu' or not source.is_contiguous()
            or not hasattr(sh, '_qden214_joint') or sh.moe_config.tp_group.world_size != 1
            or not runner._shared_gate_add_enabled or sh._megamoe_shared_weights_disposed
            or sh.parallel_mode().name != 'TENSOR_PARALLEL' or type(sh.layer.act_fn).__name__ != 'AscendSiluAndMul'):
        return None
    joint = sh._qden214_joint
    down = sh.layer.down_proj
    if joint.shape[0] not in (1025, 1040) or joint.shape[1] != 2048 or down.weight.shape != (2048, 512) or joint.dtype != source.dtype:
        return None
    from vllm_ascend.utils import shared_experts_calculation_stream
    main = torch.npu.current_stream()
    side = shared_experts_calculation_stream()
    if side == main:
        return None
    capturing = torch.npu.is_current_stream_capturing()
    if not _first214:
        print('[OPT-V2] shared branch armed (generalized NZ)', tuple(source.shape), tuple(joint.shape), source.dtype, flush=True)
        _first214 = True
    side.wait_stream(main)
    if not capturing:
        source.record_stream(side)
    with torch.npu.stream(side):
        q = F.linear(source, joint)
        act = sh.apply_activation(q[:, :1024])
        out, _ = down(act)
    return main, side, q, out, capturing

def merge214(job, routed):
    from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add
    main, side, q, out, capturing = job
    main.wait_stream(side)
    if not capturing:
        out.record_stream(main)
        q.record_stream(main)
    return shared_expert_gate_add(out, q[:, 1024:1025], routed)
