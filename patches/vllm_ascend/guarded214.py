"""TP1 fixed 4 x top8 routing for 256 local experts. Compare against init_routing_v2 first."""
import torch,triton,triton.language as tl
@triton.jit
def _route(x,ids,expanded,idx,counts,ends,scales):
    p=tl.program_id(0)
    j=tl.arange(0,32)
    labels=tl.load(ids+j)
    val=tl.load(ids+p)
    rank=tl.sum(((labels<val)|((labels==val)&(j<p))).to(tl.int32),0)
    cols=tl.arange(0,2048)
    row=tl.load(x+(p//8)*2048+cols).to(tl.float32)
    norm=tl.max(tl.abs(row),0)
    s=tl.div_rn(norm,127.)
    safe=tl.where(s==0.,1.,s)
    y=tl.extra.cann.libdevice.nearbyint(tl.div_rn(row,safe)).to(tl.int32)
    tl.store(expanded+rank*2048+cols,y.to(tl.int8))
    tl.store(idx+p,rank)
    tl.store(scales+rank,s)
    experts=p*8+tl.arange(0,8)
    count=tl.sum((labels[None,:]==experts[:,None]).to(tl.int32),1)
    end=tl.sum((labels[None,:]<=experts[:,None]).to(tl.int32),1)
    tl.store(counts+experts,count.to(tl.int64))
    tl.store(ends+experts,end.to(tl.int64))
def dispatch(x,ids):
    assert x.shape==(4,2048) and ids.shape==(4,8) and x.dtype==torch.bfloat16 and ids.dtype==torch.int32
    assert x.is_contiguous() and ids.is_contiguous()
    a=x.new_empty((32,2048),dtype=torch.int8)
    b=x.new_empty((32,),dtype=torch.int32)
    c=x.new_empty((256,),dtype=torch.int64)
    d=x.new_empty((32,),dtype=torch.float32)
    e=torch.empty_like(c)
    _route[(32,)](x,ids,a,b,c,e,d,enable_fp_fusion=False)
    return a,b,c,d,e

@triton.jit
def _diff256(c, out):
    i = tl.arange(0, 256)
    a = tl.load(c + i).to(tl.int32)
    b = tl.load(c + i - 1, mask=i > 0, other=0).to(tl.int32)
    tl.store(out + i, (a - b).to(tl.int64))

def diff256(ends):
    out = torch.empty_like(ends)
    _diff256[(1,)](ends, out)
    return out
