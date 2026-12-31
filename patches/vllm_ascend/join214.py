"""Generalized Qwen4 4-channel residual + RMSNorm for arbitrary batch size M (zero JIT per-M)."""
import torch
from functools import lru_cache
from vllm.triton_utils import triton, tl

@triton.jit
def _fold214(q, BS: tl.constexpr):
    return tl.sum(tl.reshape(q, (2, BS)), 0)

@triton.jit
def _join214(h, block, inj, g, out, norm, eps_values, M, ORDER: tl.constexpr):
    pid = tl.program_id(0)
    if pid < M * 4:
        r = pid // 4
        c = tl.arange(0, 2048)
        off = pid * 2048 + c
        hv = tl.load(h + off).to(tl.float32)
        bv = tl.load(block + r * 2048 + c).to(tl.float32)
        w = tl.load(inj + pid).to(tl.float32)
        gamma = tl.load(g + (pid % 4) * 2048 + c)
        vec_eps = tl.load(eps_values + c)
        y = (hv + bv * w).to(tl.bfloat16)
        tl.store(out + off, y)
        v = y.to(tl.float32)
        sq = v * v
        if ORDER == 0:
            q = tl.sum(sq, 0)
        elif ORDER == 1:
            a = _fold214(sq, 1024)
            b = _fold214(a, 512)
            d = _fold214(b, 256)
            e = _fold214(d, 128)
            u = _fold214(e, 64)
            q = tl.sum(u, 0)
        else:
            q = tl.sum(tl.sum(tl.reshape(sq, (32, 64)), 0), 0)
        inv = tl.minimum(2048., tl.div_rn(1.0, tl.sqrt(q * (1. / 2048.) + vec_eps)))
        result = (v * inv) * (1. + gamma)
        tl.store(norm + off, result)
    else:
        offz = M * 8192 + (pid - M * 4) * 8192 + tl.arange(0, 8192)
        tl.store(norm + offz, tl.full((8192,), 0., tl.bfloat16))

@lru_cache(maxsize=1)
def epsilon_vec214(dev):
    return torch.full((2048,), 1.e-6, dtype=torch.float32, device=dev)

def join214(h, b, i, y, eps=1.e-6, order=1):
    m = h.shape[0]
    assert eps == 1.e-6 and m >= 1 and h.shape == (m, 8192) and b.shape == (m, 2048) and i.shape == (m, 4)
    assert y.shape == (8192,) and all(t.is_contiguous() for t in (h, b, i, y))
    assert y.dtype == torch.float32 and all(t.dtype == torch.bfloat16 for t in (h, b, i))
    pad_m = ((m + 15) // 16) * 16
    out = torch.empty_like(h)
    n = h.new_empty((pad_m, 8192))
    _join214[(4 * m + (pad_m - m),)](h, b, i, y, out, n, epsilon_vec214(h.device), m, ORDER=order, enable_fp_fusion=False)
    return out, n
