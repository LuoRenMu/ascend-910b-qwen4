"""NPU-only inference candidates. Layout fixed to a TP1 4-channel Qwen4 decode."""
import torch
from vllm.triton_utils import tl,triton
@triton.jit
def _mix(x,up,out,BS:tl.constexpr):
    r=tl.program_id(0)
    pos=tl.program_id(1)*BS+tl.arange(0,BS)
    total=tl.zeros([BS],dtype=tl.float32)
    for j in tl.static_range(4):
        off=r*8192+j*2048+pos
        f=tl.load(up+off).to(tl.float32)
        v=tl.load(x+off).to(tl.float32)
        denom=1.+tl.exp(-f)
        # Keep the original sigmoid-then-multiply rounding boundary.
        coeff=tl.minimum(1.0,tl.div_rn(1.,denom))
        total+=coeff*v*0.25
    tl.store(out+r*2048+pos,total)
def mix(x,up):
    n=x.shape[0];out=x.new_empty((n,2048))
    assert x.is_contiguous() and up.is_contiguous() and x.shape==up.shape and x.shape[1]==8192
    _mix[(n,4)](x,up,out,BS=512,enable_fp_fusion=False)
    return out
@triton.jit
def _act(x,a,inj):
    r=tl.program_id(0)
    c=tl.arange(0,512)
    f=tl.load(x+r*272+c,mask=c<260,other=0.).to(tl.float32)*0.25
    denom=1.+tl.exp(-f)
    tl.store(a+r*256+c,tl.div_rn(f,denom),mask=c<256)
    tl.store(inj+r*4+c-256,(tl.div_rn(1.0,denom))*2.,mask=(c>=256)&(c<260))
def act(y):
    n=y.shape[0]; assert y.shape[1]==272 and y.is_contiguous()
    a=y.new_empty((n,256));i=y.new_empty((n,4))
    _act[(n,)](y,a,i,enable_fp_fusion=False)
    return a,i

@triton.jit
def _squares(X,r):
    idx=r*2048+tl.arange(0,64)
    s0=tl.load(X+idx+0).to(tl.float32)
    s0=s0*s0
    s1=tl.load(X+idx+64).to(tl.float32)
    s1=s1*s1
    s2=tl.load(X+idx+128).to(tl.float32)
    s2=s2*s2
    s3=tl.load(X+idx+192).to(tl.float32)
    s3=s3*s3
    s4=tl.load(X+idx+256).to(tl.float32)
    s4=s4*s4
    s5=tl.load(X+idx+320).to(tl.float32)
    s5=s5*s5
    s6=tl.load(X+idx+384).to(tl.float32)
    s6=s6*s6
    s7=tl.load(X+idx+448).to(tl.float32)
    s7=s7*s7
    s8=tl.load(X+idx+512).to(tl.float32)
    s8=s8*s8
    s9=tl.load(X+idx+576).to(tl.float32)
    s9=s9*s9
    s10=tl.load(X+idx+640).to(tl.float32)
    s10=s10*s10
    s11=tl.load(X+idx+704).to(tl.float32)
    s11=s11*s11
    s12=tl.load(X+idx+768).to(tl.float32)
    s12=s12*s12
    s13=tl.load(X+idx+832).to(tl.float32)
    s13=s13*s13
    s14=tl.load(X+idx+896).to(tl.float32)
    s14=s14*s14
    s15=tl.load(X+idx+960).to(tl.float32)
    s15=s15*s15
    s16=tl.load(X+idx+1024).to(tl.float32)
    s16=s16*s16
    s17=tl.load(X+idx+1088).to(tl.float32)
    s17=s17*s17
    s18=tl.load(X+idx+1152).to(tl.float32)
    s18=s18*s18
    s19=tl.load(X+idx+1216).to(tl.float32)
    s19=s19*s19
    s20=tl.load(X+idx+1280).to(tl.float32)
    s20=s20*s20
    s21=tl.load(X+idx+1344).to(tl.float32)
    s21=s21*s21
    s22=tl.load(X+idx+1408).to(tl.float32)
    s22=s22*s22
    s23=tl.load(X+idx+1472).to(tl.float32)
    s23=s23*s23
    s24=tl.load(X+idx+1536).to(tl.float32)
    s24=s24*s24
    s25=tl.load(X+idx+1600).to(tl.float32)
    s25=s25*s25
    s26=tl.load(X+idx+1664).to(tl.float32)
    s26=s26*s26
    s27=tl.load(X+idx+1728).to(tl.float32)
    s27=s27*s27
    s28=tl.load(X+idx+1792).to(tl.float32)
    s28=s28*s28
    s29=tl.load(X+idx+1856).to(tl.float32)
    s29=s29*s29
    s30=tl.load(X+idx+1920).to(tl.float32)
    s30=s30*s30
    s31=tl.load(X+idx+1984).to(tl.float32)
    s31=s31*s31
    s0=s0+s16
    s1=s1+s17
    s2=s2+s18
    s3=s3+s19
    s4=s4+s20
    s5=s5+s21
    s6=s6+s22
    s7=s7+s23
    s8=s8+s24
    s9=s9+s25
    s10=s10+s26
    s11=s11+s27
    s12=s12+s28
    s13=s13+s29
    s14=s14+s30
    s15=s15+s31
    s0=s0+s8
    s1=s1+s9
    s2=s2+s10
    s3=s3+s11
    s4=s4+s12
    s5=s5+s13
    s6=s6+s14
    s7=s7+s15
    s0=s0+s4
    s1=s1+s5
    s2=s2+s6
    s3=s3+s7
    s0=s0+s2
    s1=s1+s3
    s0=s0+s1
    return tl.sum(s0,0)
@triton.jit
def _normalize_only(X,g,norm,eps_values):
    pid=tl.program_id(0)
    off=pid*2048+tl.arange(0,2048)
    gamma=tl.load(g+(pid%4)*2048+tl.arange(0,2048))
    v=tl.load(X+off).to(tl.float32)
    q=_squares(X,pid)
    vec_eps=tl.load(eps_values+tl.arange(0,2048))
    inv=tl.minimum(2048.,tl.div_rn(1.0,tl.sqrt(q*(1./2048.)+vec_eps)))
    result=(v*inv)*(1.+gamma)
    tl.store(norm+off,result)
from functools import lru_cache
@lru_cache(maxsize=1)
def epsilon_vec(dev):
    return torch.full((2048,),1.e-6,dtype=torch.float32,device=dev)
def norm(h,b,i,y,eps,pad):
    from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final
    m=h.shape[0]
    assert eps==1e-6 and 0<m<=16 and h.shape==(m,8192) and b.shape==(m,2048) and i.shape==(m,4)
    assert y.shape==(8192,) and all(t.is_contiguous() for t in (h,b,i,y))
    out=_hc_combine_final(h,b,i,4)
    n=h.new_zeros((16,8192))
    _normalize_only[(m*4,)](out,y,n,epsilon_vec(h.device),enable_fp_fusion=False)
    return out,n
