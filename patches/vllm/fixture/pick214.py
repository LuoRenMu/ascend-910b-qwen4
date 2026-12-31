"""Four-row target verification for greedy MTP. Keep all vocabulary entries.
Block sizes and tie order mirror the Ascend sampler, including the bonus token.
"""
import torch,triton,triton.language as tl
@triton.jit
def _max214(X,V,I,S:tl.constexpr,START:tl.constexpr,BS:tl.constexpr):
    row=tl.program_id(0)+START
    b=tl.program_id(1)
    off=b*BS+tl.arange(0,BS)
    z=tl.load(X+row*S+off,mask=off<248320,other=-float('inf')).to(tl.float32)
    v,j=tl.max(z,axis=0,return_indices=True)
    tl.store(V+row*256+b,v)
    tl.store(I+row*256+b,b*BS+j)
@triton.jit
def _finish214(V,I,D,T,N):
    accepted=1
    length=1
    for row in tl.static_range(3):
        j=tl.arange(0,32)
        local=tl.load(V+row*256+j,mask=j<31,other=-float('inf'))
        p=tl.argmax(local,axis=0)
        y=tl.load(I+row*256+p)
        token=tl.load(D+row+1)
        tl.store(T+row,y)
        accepted=accepted & (token==y).to(tl.int32)
        length+=accepted
    q=tl.arange(0,256)
    v=tl.load(V+3*256+q,mask=q<243,other=-float('inf'))
    v=tl.where(v==v,v,-float('inf'))
    best=tl.argmax(v,axis=0)
    bonus=tl.load(I+3*256+best)
    tl.store(T+3,bonus)
    tl.store(N,length)
def greedy214(x,d):
    assert x.shape==(4,248320) and x.stride(1)==1 and d.shape==(4,) and d.is_contiguous()
    v=x.new_empty((4,256),dtype=torch.float32)
    i=d.new_empty((4,256),dtype=torch.int64)
    y=d.new_empty((1,4),dtype=torch.int64)
    n=d.new_empty((1,),dtype=torch.int32)
    _max214[(3,31)](x,v,i,x.stride(0),0,8192)
    _max214[(1,243)](x,v,i,x.stride(0),3,1024)
    _finish214[(1,)](v,i,d,y,n)
    return y,n
