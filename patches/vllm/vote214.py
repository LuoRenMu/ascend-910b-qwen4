"""Use only this request's committed output and its first two verified-by-target-later proposals."""
import torch
import triton
import triton.language as tl
@triton.jit
def _vote214(ids,length,prompt,slot,draft,work,WIDTH:tl.constexpr,ROWS:tl.constexpr,BS:tl.constexpr):
    prior=tl.arange(0,256)
    row=tl.load(slot).to(tl.int32)
    ok=(row>=0)&(row<ROWS)
    r=tl.where(ok,row,0)
    end=tl.maximum(0,tl.minimum(tl.load(length+r).to(tl.int32),WIDTH))
    begin=tl.maximum(0,tl.minimum(tl.load(prompt+r).to(tl.int32),end))
    complete=tl.where(ok,end-begin,0)
    p0=tl.load(draft).to(tl.int32)
    p1=tl.load(draft+1).to(tl.int32)
    # prior 0 is p1, 1 is p0, 2 is last committed token.
    start=end-1-prior
    valid=prior<complete
    a=tl.load(ids+r*WIDTH+tl.maximum(0,start),mask=valid,other=-1)
    z=tl.load(ids+r*WIDTH+tl.minimum(WIDTH-1,tl.maximum(0,start+1)),mask=(prior>=1)&(prior<=complete),other=-1)
    u=tl.load(ids+r*WIDTH+tl.minimum(WIDTH-1,tl.maximum(0,start+2)),mask=(prior>=2)&(prior<=complete+1),other=-1)
    b=tl.where(prior==0,p0,z)
    vals=tl.where(prior==0,p1,tl.where(prior==1,p0,u))
    w=1+(prior<32).to(tl.int32)+32*(b==p1).to(tl.int32)+96*((b==p1)&(a==p0)).to(tl.int32)
    w=tl.where(vals>=0,w,0)
    offset=tl.program_id(0)*BS+tl.arange(0,BS)
    fx=end+1-offset
    h=tl.load(ids+r*WIDTH+tl.minimum(WIDTH-1,tl.maximum(0,fx)),mask=(offset>=2)&(offset<=complete+1),other=-1)
    cand=tl.where(offset==0,p1,tl.where(offset==1,p0,h))
    scores=tl.sum(tl.where(cand[:,None]==vals[None,:],w[None,:],0),1)
    tl.store(work+offset,tl.where(cand>=0,scores*256+255-offset,-1))
    tl.store(work+256+offset,cand)

@triton.jit
def _winner214(work,draft):
    off=tl.arange(0,256)
    ranks=tl.load(work+off)
    vals=tl.load(work+off+256)
    top=tl.max(ranks,0)
    winner=tl.max(tl.where(ranks==top,vals,0),0)
    tl.store(draft+2,winner.to(tl.int64))

def predict214(ids,length,prompt,slot,draft,work,bs=16):
    _vote214[(256//bs,)](ids,length,prompt,slot,draft,work,WIDTH=ids.shape[1],ROWS=ids.shape[0],BS=bs)
    _winner214[(1,)](work,draft)

def reference214(h):
    # h = current generated tokens followed by two MTP proposals, no prompt.
    from collections import Counter
    votes=Counter()
    for d in range(1,min(256,len(h))+1):
        a=d<len(h) and h[-d-1]==h[-1]
        b=d+1<len(h) and h[-d-2]==h[-2]
        votes[h[-d]]+=1+int(d<=32)+32*int(a)+96*int(a and b)
    return votes.most_common(1)[0][0]

def prepare214(runner):
    sp=runner.speculator
    mgr=getattr(sp,"decode_cudagraph_manager",None)
    desc=getattr(mgr,"_vote214_desc",None)
    r=runner.req_states
    v=r.all_token_ids.gpu
    eligible=(desc is not None and desc in mgr.graphs and mgr._vote214_base in mgr.graphs
        and type(sp).__name__=="AscendMTPSpeculator" and sp.num_speculative_steps==3
        and sp.draft_logits is None and sp.acceptance_estimator is None and not sp.supports_decode_metadata_update
        and sp.speculative_config.draft_sample_method=="greedy" and not sp.use_dcp
        and sp.pcp_manager is None and sp.dp_size==1 and runner.parallel_config.tensor_parallel_size==1
        and not runner.use_pp and runner.vllm_config.watermark_config is None
        and v.ndim==2 and v.is_contiguous() and v.dtype==torch.int32 and v.device.type=="npu"
        and v.shape[1]==65536 and r.total_len.gpu.dtype==r.prompt_len.gpu.dtype==torch.int32
        and sp.draft_tokens.dtype==torch.int64 and sp.draft_tokens.shape[1]==3)
    print('[QV214] prepared',eligible,type(sp).__name__,type(mgr).__name__,desc,v.shape,v.device,sp.speculative_config.draft_sample_method,flush=True)
    if not eligible:return
    runner._vote214_work=torch.empty((512,),device=v.device,dtype=torch.int32)
    runner._vote214_req=None
    runner._vote214_active=0
    runner._vote214_regular=0
    runner._vote214_trace=False
    # Compile and verify the id lookup on separate buffers without changing model state.
    test=torch.zeros((1,3),device=v.device,dtype=torch.int64)
    test[0,1]=199
    fake=torch.zeros_like(v)
    bound=torch.zeros((v.shape[0],),device=v.device,dtype=torch.int32)
    slot=torch.zeros(1,device=v.device,dtype=torch.int64)
    predict214(fake,bound,bound,slot,test,runner._vote214_work)
    assert test.cpu().tolist()==[[0,199,199]]
    print('[QV214] selector warmup OK',flush=True)

def choose214(r,b,n):
    if not hasattr(r,'_vote214_work'):return False
    if b.num_reqs!=1:
        r._vote214_req=None
        return False
    if b.has_prefill:
        import os
        r._vote214_req=None
        k=int(b.idx_mapping_np[0])
        if (0<=k<r.req_states.all_token_ids.gpu.shape[0] and
            r.sampler.sampling_states.temperature.np[k]==0 and
            not os.path.exists('/root/.cache/disable-vote214')):
            r._vote214_req=b.req_ids[0]
            r._vote214_trace=os.path.isfile('/root/.cache/observe-vote214')
        return False
    if (not r._vote214_req or r._vote214_req!=b.req_ids[0] or n!=3 or b.num_tokens!=4
        or b.num_draft_tokens!=3 or not b.decode_graph_eligible or b.idx_mapping.dtype!=torch.int64):
        return False
    slot=int(b.idx_mapping_np[0])
    if (slot<0 or slot>=r.req_states.all_token_ids.gpu.shape[0] or
        r.sampler.sampling_states.temperature.np[slot]!=0 or r.adaptive_verification is not None):
        return False
    mgr=r.speculator.decode_cudagraph_manager
    mgr._vote214_request=True
    return True

def finish214(r,b,draft):
    mgr=r.speculator.decode_cudagraph_manager
    mgr._vote214_request=False
    state=r.req_states
    assert draft.shape==(1,3) and draft.dtype==torch.int64
    predict214(state.all_token_ids.gpu,state.total_len.gpu,state.prompt_len.gpu,b.idx_mapping,draft,r._vote214_work)
    r._vote214_active+=1
    if r._vote214_active in (1,100,500,1000,1500,2000,2500,3000):
        print('[QV214] third slots',r._vote214_active,'short graph replays',mgr._vote214_replays,flush=True)
    if r._vote214_trace:
        # Only our short deterministic instrumentation request, outside timed runs.
        import json
        k=int(b.idx_mapping_np[0])
        L=int(state.total_len.gpu[k].item())
        P=int(state.prompt_len.np[k])
        assert 0<=P<=L<=state.all_token_ids.gpu.shape[1]
        h=state.all_token_ids.gpu[k,max(P,L-256):L].cpu().tolist()
        out=draft[0].cpu().tolist()
        expect=reference214(h+out[:2])
        with open('/root/.cache/checked-votes.jsonl','a')as f:
            f.write(json.dumps(dict(generated=L-P,actual=out[2],wanted=expect,replays=mgr._vote214_replays,slots=r._vote214_active))+'\n')
