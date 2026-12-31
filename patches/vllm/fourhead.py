"""Qwen4 draft only. Use the original BF16 head for the final decision over k candidates."""
import torch,torch_npu
import torch.nn.functional as F
def init4(raw,layout='kn',smooth=True):
    assert raw.ndim==2 and raw.shape[1]==2048 and raw.dtype==torch.bfloat16
    codes=[];scales=[]
    for x in raw.split(8192):
        if smooth:
            # Symmetric clipping of individual rows reduces influence of isolated outliers.
            f=x.float()
            bound=(f.square().mean(-1,keepdim=True).sqrt()*2.80).clamp_min(1e-12)
            x=f.maximum(-bound).minimum(bound).bfloat16()
        inp,scale=torch_npu.npu_dynamic_quant(x.contiguous(),dst_type=torch.quint4x2)
        assert inp.shape==(x.shape[0],256) and inp.dtype==torch.int32
        if layout=='nk':
            codes.append(inp)
        else:
            # Pack along output channels, one group of eight INT4 in one INT32.
            inv=scale.reshape(1,-1).clamp_min(1e-20).reciprocal()
            qt=(x.float().t()*inv).round().clamp(-8,7)
            packed=torch_npu.npu_quantize(qt.contiguous(),torch.ones(1,device=raw.device,dtype=torch.float32),None,torch.quint4x2,-1,False)
            codes.append(packed)
        scales.append(scale)
    result=torch.cat(codes,dim=(0 if layout=='nk'else 1))
    if layout=='nk':result=result.t()
    scale=torch_npu.npu_trans_quant_param(torch.cat(scales).flatten().float())
    if layout=="kn":
        assert raw.shape[0]==248320
        return tuple((u.contiguous(),v.contiguous())for u,v in zip(result.chunk(4,1),scale.chunk(4)))
    return result,scale
def propose4(w,x):
    q,_=torch_npu.npu_dynamic_quant(x.contiguous(),dst_type=torch.quint4x2)
    if isinstance(w[0],tuple):
        return torch.cat([torch_npu.npu_quant_matmul(q,u,v,output_dtype=torch.float16)for u,v in w],-1)
    return torch_npu.npu_quant_matmul(q,w[0],w[1],output_dtype=torch.float16)
def rerank4(q,x,raw,k):
    ids=q.topk(k,dim=-1,sorted=False).indices
    if x.shape[0]==1:
        weights=torch.index_select(raw,0,ids.flatten())
        logits=F.linear(x,weights)
    else:
        weights=torch.index_select(raw,0,ids.flatten()).view(x.shape[0],k,-1)
        logits=torch.bmm(x.unsqueeze(1),weights.transpose(1,2)).squeeze(1)
    logits=logits.masked_fill(logits.isnan(),float('-inf'))
    top=logits.amax(-1,keepdim=True)
    return torch.where(logits==top,ids,raw.shape[0]).amin(-1)
