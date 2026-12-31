"""Optional single-request fast path, for use inside the vLLM spec_decode package."""
import torch
from vllm.triton_utils import triton,tl
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from .pick214 import _max214
@triton.jit
def _commit214(V,I,X,Idx,Pos,First,Local,Req,Seq,T,N,R):
    accepted=1
    length=1
    slot=tl.load(Req)
    pre=tl.load(First+slot)
    for row in tl.static_range(3):
        j=tl.arange(0,32)
        local=tl.load(V+row*256+j,mask=j<31,other=-float('inf'))
        p=tl.argmax(local,axis=0)
        y=tl.load(I+row*256+p)
        k=tl.load(Idx+row+1)
        token=tl.load(X+k)
        pos=tl.load(Pos+k)
        lpos=tl.load(Local+row+1)
        placeholder=(lpos>0)&(pos-lpos<pre)
        token=tl.where(placeholder,-1,token)
        tl.store(T+row,y)
        accepted=accepted & (token==y).to(tl.int32)
        length+=accepted
    q=tl.arange(0,256)
    v=tl.load(V+3*256+q,mask=q<243,other=-float('inf'))
    v=tl.where(v==v,v,-float('inf'))
    best=tl.argmax(v,axis=0)
    bonus=tl.load(I+3*256+best)
    tl.store(T+3,bonus)
    prefill=tl.load(Seq)<pre
    tl.store(N,tl.where(prefill,0,length))
    tl.store(R,tl.where(prefill,0,4-length))

def eligible214(rs,x,b,draft_logits,entropy):
    if (entropy or draft_logits is not None or rs.num_speculative_steps!=3 or rs.synthetic_conditional_rates is not None
         or rs.use_block_verification or rs.enable_adaptive_verification or rs.fly_window_size or rs.watermark_key is not None
         or b.num_reqs!=1 or b.num_tokens!=4 or b.num_draft_tokens!=3 or b.has_prefill or not b.decode_graph_eligible
         or x.shape!=(4,248320) or x.device.type!='npu' or x.dtype not in (torch.float32,torch.bfloat16)
         or x.stride(1)!=1 or x.stride(0)!=248320):
        return False
    s=rs.sampler
    if (type(s) is not Sampler or s.compute_nans or s.use_fp64_gumbel or s.return_sampling_mask
         or s.trace_replay_state is not None or s.num_speculative_tokens!=4):
        return False
    k=int(b.idx_mapping_np[0])
    if (s.sampling_states.temperature.np[k]!=0 or s.needs_logits_processing[k] or s.may_mask_logits[k]
         or not (b.cu_num_logits_np[0]==0 and b.cu_num_logits_np[1]==4)
         or s.get_logprobs_dims(b.idx_mapping_np) is not None):return False
    return (b.input_ids.is_contiguous() and b.positions.is_contiguous() and b.logits_indices.is_contiguous()
        and b.expanded_local_pos.is_contiguous() and b.logits_indices.numel()==4
        and b.expanded_local_pos.numel()==4 and b.input_ids.numel()>=4 and b.positions.numel()>=4
        and b.input_ids.dtype==torch.int32 and b.positions.dtype==torch.int64)

def call214(rs,x,b):
    v=x.new_empty((4,256),dtype=torch.float32)
    i=x.new_empty((4,256),dtype=torch.int64)
    y=x.new_empty((1,4),dtype=torch.int64)
    n=x.new_empty((1,),dtype=torch.int32)
    r=x.new_empty((1,),dtype=torch.int32)
    _max214[(3,31)](x,v,i,248320,0,8192)
    _max214[(1,243)](x,v,i,248320,3,1024)
    _commit214[(1,)](v,i,b.input_ids,b.logits_indices,b.positions,
        rs.sampler.req_states.prefill_len.gpu,b.expanded_local_pos,b.idx_mapping,b.seq_lens,y,n,r)
    return SamplerOutput(sampled_token_ids=y,logprobs_tensors=None,num_nans=None,num_sampled=n,num_rejected=r,sampling_mask_tensors=None)
