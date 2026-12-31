"""Orthogonal transforms change only the proposal scores. Full-precision candidate re-ranking uses the unchanged original rows."""
import torch,torch_npu
def rotation214(n=2048):
    assert n==2048
    m=torch.ones(1,1)
    while m.shape[0]<n:
        m=torch.cat([torch.cat([m,m],1),torch.cat([m,-m],1)],0)
    signs=torch.randint(2,(n,1),generator=torch.Generator().manual_seed(140294)).float()*2-1
    return (m*signs/32.).bfloat16().npu()
def rotate_weights214(raw,r):
    return torch.cat([torch.mm(a,r)for a in raw.split(4096)],0)
