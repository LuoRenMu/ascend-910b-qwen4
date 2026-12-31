"""Generalized Qwen4 TP1 HC residual + RMSNorm + NZ mix for all decode batch sizes."""
import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final
from . import strict214 as sk
from .join214 import join214

seen = set()

def _hc_214(x: torch.Tensor, b: torch.Tensor, i: torch.Tensor, gamma: torch.Tensor, full: torch.Tensor,
            up: torch.Tensor, nzd: torch.Tensor, nzu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    if (1 <= m <= 256 and x.shape == (m, 8192) and b.shape == (m, 2048) and i.shape == (m, 4)
        and full.shape == (272, 8192) and up.shape == (8192, 256) and gamma.shape == (8192,)
        and gamma.dtype == torch.float32 and nzd.shape == full.shape and nzu.shape == up.shape and
        all(v.dtype == torch.bfloat16 and v.is_contiguous() for v in (x, b, i, full, up))):
        if m not in seen:
            print('[OPT-V2] joined residual RMS selected', m, flush=True)
            seen.add(m)
        z, n = join214(x, b, i, gamma, order=1)
        t = F.linear(n, nzd)[:m]
        a, inj = sk.act(t)
        return z, sk.mix(n[:m], F.linear(a, nzu)), inj
    z = _hc_combine_final(x, b, i, 4)
    out = torch.ops.cann_ops_transformer.text_gated_residual(
        z.unsqueeze(0), full[:256], up, w_gate=full[256:260],
        channels=4, gamma=gamma, eps=1e-6, need_backward=False)
    return z, out[0].squeeze(0), out[1].squeeze(0)

def _hc_fake(x, b, i, gamma, full, up, nzd, nzu):
    return x.new_empty(x.shape), x.new_empty((x.shape[0], 2048)), x.new_empty((x.shape[0], 4))

direct_register_custom_op(op_name="qwen4_precise_hc_214", op_func=_hc_214,
    fake_impl=_hc_fake, mutates_args=[], dispatch_key="PrivateUse1")
