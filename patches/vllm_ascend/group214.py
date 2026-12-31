"""Fuse both QSA metadata paths for decode-sized tiles with at most 32 requests."""
import torch
import triton
import triton.language as tl
if __package__:
    from .address214 import build214
else:
    from address214 import build214

@triton.jit
def _div4_214(x):
    return tl.where(x >= 0, x // 4, -((3 - x) // 4))

@triton.jit(do_not_specialize=['n','mapped','r','work_len','pitch'])
def _meta_group214(q_offsets,lens,old_slots,tab,req_id,logical,visible,slots,work,
                   n,mapped,r,work_len,pitch,RING:tl.constexpr):
    tile=tl.program_id(0)
    i=tile*8+tl.arange(0,8)
    j=tl.arange(0,32)
    end=tl.load(q_offsets+j+1, j<r, other=0)
    start=tl.load(q_offsets+j,j<r,other=0)
    seq=tl.load(lens+j,j<r,other=0)
    touch=(i[:,None]>=end[None,:]) & (j[None,:]<r)
    idx=tl.minimum(tl.sum(touch.to(tl.int32),1),r-1)
    idx=tl.where(i<mapped,idx,0)
    use=(i[:,None] >= 0) & (idx[:,None]==j[None,:])
    limit=tl.sum(tl.where(use,end[None,:],0),1)
    length=tl.sum(tl.where(use,seq[None,:],0),1)
    pos=tl.where(i<mapped,length-limit+i,-1)
    safe=tl.maximum(pos,0)
    vis=tl.maximum(0,tl.minimum(pos+1,length))
    active=i<n
    if RING:
        phys=tl.load(tab+idx*pitch,active,other=0)
        ok=(pos>=0) & (phys>0) & (i+8>=limit)
        loc=phys.to(tl.int64)*8+(safe%8).to(tl.int64)
        count=vis
    else:
        page=safe//128
        valid=active & (page<513)
        phys=tl.load(tab+idx*pitch+tl.minimum(page,512),valid,other=-1)
        prev=tl.load(old_slots+i,active,other=-1)
        ok=(pos>=0) & valid & (phys>=0) & ((safe%4)==3) & (prev>=0)
        loc=phys.to(tl.int64)*32+((safe//4)%32).to(tl.int64)
        count=vis//4
        num=tl.where(end>start,tl.maximum(1,_div4_214(seq)-_div4_214(seq-end+start)),0)
        offsets=tl.sum(tl.where(j[:,None]>=j[None,:],num[None,:],0),1)
        preceding=((offsets[None,:]<=i[:,None]) & (j[None,:]<r))
        req=tl.sum(preceding.to(tl.int32),1)
        local=i-tl.sum(tl.where(preceding,num[None,:],0),1)
        tl.store(work+2*i,tl.where(req<r,req,-1),i<work_len)
        tl.store(work+2*i+1,tl.where(req<r,local,-1),i<work_len)
    tl.store(req_id+i,idx,active)
    tl.store(logical+i,pos.to(tl.int64),active)
    tl.store(visible+i,count,active)
    tl.store(slots+i,tl.where(ok,loc,-1),active)

_groups_seen=set()
def metadata214(common_attn_metadata, token_to_req_buffer, logical_positions_buffer, visible_blocks_buffer,
        slot_mapping_buffer, *, storage_block_size, compress_ratio, circular_buffer_size=0,
        k_work_metadata_buffer=None, request_capacity=None):
    c=common_attn_metadata
    n=c.num_actual_tokens
    q=c.query_start_loc
    r=q.shape[0]-1
    arr=(token_to_req_buffer,logical_positions_buffer,visible_blocks_buffer,slot_mapping_buffer)
    k=k_work_metadata_buffer
    ring=circular_buffer_size
    ratio=compress_ratio
    b=storage_block_size
    def other():
        return build214(c,*arr,storage_block_size=b,compress_ratio=ratio,circular_buffer_size=ring,
            k_work_metadata_buffer=k,request_capacity=request_capacity)
    if not (2<=r<=32 and n in (r,4*r)):
        return other()
    seq=c.seq_lens
    tab=c.block_table_tensor
    raw=c.slot_mapping
    capacity=(n+3*r)//4 if not ring else 0
    if (q.device.type!='npu' or seq.shape!=(r,) or q.ndim!=1 or c.query_start_loc_cpu.shape!=q.shape
        or c.query_start_loc_cpu.device.type!='cpu' or getattr(c,'_token_to_req_indices_cache',True) is not None
        or q.dtype!=torch.int32 or seq.dtype!=torch.int32 or raw.dtype not in (torch.int64,torch.int32)
        or raw.ndim!=1 or raw.numel()<n or tab.dtype!=torch.int32 or tab.ndim!=2 or tab.shape[0]!=r
        or tab.stride(1)!=1 or not (1<=tab.stride(0)<=65536)
        or tuple(x.dtype for x in arr)!=(torch.int32,torch.int64,torch.int32,torch.int64)
        or any(x.device!=q.device or not x.is_contiguous() for x in (*arr,seq,q,raw))
        or tab.device!=q.device or any(x.ndim!=1 or x.numel()<n for x in arr)
        or not ((ring==8 and ratio==1 and k is None and tab.shape[1]==1)
                or (ring==0 and b==32 and ratio==4 and tab.shape[1]==513 and k is not None
                    and k.shape==(capacity,2) and k.dtype==torch.int32 and k.is_contiguous() and k.device==q.device))):
        return other()
    mapped=int(c.query_start_loc_cpu[-1])
    if not 0<=mapped<=n:return other()
    slot_mapping_buffer.fill_(-1)
    _meta_group214[((n+7)//8,)](q,seq,raw,tab,*arr,k if k is not None else visible_blocks_buffer,
        n,mapped,r,capacity,tab.stride(0),bool(ring))
    c._token_to_req_indices_cache=token_to_req_buffer[:n]
    key=(n,r,ring,b)
    if key not in _groups_seen:
        print('[QAG214] metadata',key,flush=True)
        _groups_seen.add(key)
    return tuple(x[:n]for x in arr)
