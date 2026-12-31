"""Single-request QSA ring and compressed metadata. Raw attention stays unchanged."""
import torch
import triton
import triton.language as tl

@triton.jit
def _qsa214(q_offsets, lens, old_slots, table, req_id, logical, visible, slots, work,
            N:tl.constexpr, MAPPED:tl.constexpr, RING:tl.constexpr,
            WIDTH:tl.constexpr, BLOCK:tl.constexpr, RATIO:tl.constexpr):
    # query_start_loc is on device. It can change on every replay.
    i = tl.arange(0, 8)
    start = tl.load(q_offsets)
    end = tl.load(q_offsets+1)
    seq = tl.load(lens)
    active = i < N
    # seq - (end - start) + (i - start)
    pos = tl.where(i < MAPPED, seq - end + i, -1)
    safe = tl.maximum(pos, 0)
    seen = tl.minimum(tl.maximum(pos+1, 0) // RATIO, tl.maximum(seq, 0) // RATIO)
    if RING > 0:
        block = tl.load(table)
        ok = (pos >= 0) & (block > 0) & (i + RING >= end)
        address = block.to(tl.int64) * RING + (safe % RING).to(tl.int64)
    else:
        loc = safe // RATIO
        page = loc // BLOCK
        valid = (page < WIDTH) & active
        phys = tl.load(table + tl.minimum(page, WIDTH-1), valid, other=-1)
        prev = tl.load(old_slots + i, active, other=-1)
        ok = (phys >= 0) & valid & (pos >= 0) & ((safe+1) % RATIO == 0) & (prev >= 0)
        address = phys.to(tl.int64) * BLOCK + (loc % BLOCK).to(tl.int64)
        # work capacity is exactly one row for N<=4, RATIO=4, one request.
        # A nonempty request always owns at least one work item.
        v = tl.where(end > start, 0, -1)
        tl.store(work, v)
        tl.store(work + 1, v)
    tl.store(req_id+i, i*0, active)
    tl.store(logical+i, pos.to(tl.int64), active)
    tl.store(visible+i, seen, active)
    tl.store(slots+i, tl.where(ok, address, -1), active)


_counts214=set()
def build214(common_attn_metadata, token_to_req_buffer, logical_positions_buffer, visible_blocks_buffer,
             slot_mapping_buffer, *, storage_block_size, compress_ratio, circular_buffer_size=0,
             k_work_metadata_buffer=None, request_capacity=None):
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
    c=common_attn_metadata
    n=c.num_actual_tokens
    q=c.query_start_loc
    seq=c.seq_lens
    tab=c.block_table_tensor
    raw=c.slot_mapping
    k=k_work_metadata_buffer
    ring=circular_buffer_size
    b=storage_block_size
    ratio=compress_ratio
    arrays=(token_to_req_buffer,logical_positions_buffer,visible_blocks_buffer,slot_mapping_buffer)
    def stock():
        return _build_qsa_metadata_torch(c,*arrays,storage_block_size=b,compress_ratio=ratio,
            circular_buffer_size=ring,k_work_metadata_buffer=k,request_capacity=request_capacity)
    if (n not in (4,1) or q.shape!=(2,) or seq.shape!=(1,) or c.query_start_loc_cpu.shape!=(2,)
        or q.device.type!='npu' or c.query_start_loc_cpu.device.type!='cpu'
        or getattr(c,'_token_to_req_indices_cache',True) is not None
        or not ((ring==8 and ratio==1 and k is None)
                or (ring==0 and b==32 and ratio==4 and k is not None and k.shape==(1,2)
                    and k.dtype==torch.int32 and k.is_contiguous() and k.device==q.device))):
        return stock()
    mapped=int(c.query_start_loc_cpu[-1])
    if (not 0<=mapped<=n or q.dtype!=torch.int32 or seq.dtype!=torch.int32
        or raw.dtype not in (torch.int64,torch.int32) or raw.ndim!=1 or raw.numel()<n
        or tab.dtype!=torch.int32 or tab.ndim!=2 or tab.shape[0]!=1 or tab.shape[1]<1 or tab.stride(1)!=1
        or tuple(x.dtype for x in arrays)!=(torch.int32,torch.int64,torch.int32,torch.int64)
        or any(x.device!=q.device or not x.is_contiguous() for x in (*arrays,seq,q,raw,tab))
        or any(x.ndim!=1 or x.numel()<n for x in arrays)):
        return stock()
    slot_mapping_buffer.fill_(-1)
    _qsa214[(1,)](q,seq,raw,tab,*arrays,k if k is not None else visible_blocks_buffer,
                  n,mapped,ring,tab.shape[1],b,ratio)
    c._token_to_req_indices_cache=token_to_req_buffer[:n]
    key=(n,ring,b,ratio,tab.shape[1],mapped)
    if key not in _counts214:
        print('[QA214] metadata',key,flush=True)
        _counts214.add(key)
    return tuple(x[:n] for x in arrays)
