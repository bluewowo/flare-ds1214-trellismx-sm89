"""TP4 batch-one lookup proposals. Only the target verifier can advance sequence state."""
import torch,triton
import triton.language as tl
ring=None
@triton.jit
def _absorb(hist, gen, start, lengths, tokens, N:tl.constexpr, B:tl.constexpr, W:tl.constexpr):
    g=tl.load(gen).to(tl.int64)
    pos=tl.load(start).to(tl.int64)
    n=tl.minimum(tl.load(lengths),N)
    old=tl.load(hist+W)
    last=tl.load(hist+W+1)
    first=tl.where((g==old)&(pos==last)&(pos>0),tl.load(hist+W+2),pos)
    i=tl.arange(0,B)
    data=tl.load(tokens+i,mask=i<n,other=0)
    tl.store(hist+((pos+i)&(W-1)),data,i<n)
    tl.store(hist+W,g,n>0)
    tl.store(hist+W+1,pos+n,n>0)
    tl.store(hist+W+2,first,n>0)
@triton.jit
def _match(hist,gen,before,cand,drafts,valid,conf,D:tl.constexpr,W:tl.constexpr):
    p=tl.load(before).to(tl.int64)
    first=tl.maximum(tl.load(hist+W+2),p-W)
    ok=(tl.load(hist+W)==tl.load(gen))&(tl.load(hist+W+1)==p)
    j=tl.arange(0,W)
    pos=p-1-j
    match=ok&(pos>=first)&(pos+D<p)&(tl.load(hist+(pos&(W-1)))==tl.load(cand))
    length=match.to(tl.int32)
    for k in tl.static_range(1,6):
        match=match&(pos-k>=first)&(tl.load(hist+((pos-k)&(W-1)))==tl.load(hist+((p-k)&(W-1))))
        length+=match.to(tl.int32)
    best=tl.max(length*W+(W-1-j),axis=0)
    score=best//W
    h=p-W+(best%W)
    for col in tl.static_range(D):
        x=tl.load(hist+((h+col+1)&(W-1)))
        val=tl.where((score>=1)&(x>=0)&(x<129280),x,0)
        tl.store(cand+1+col,val)
        tl.store(drafts+col,val)
        tl.store(valid+col,1)
        tl.store(conf+col,tl.where(score>=4,0.96,tl.where(score>=2,0.72,tl.where(score>=1,0.22,0.01))))
def init(device):
    global ring
    ring=torch.zeros(4096+3,dtype=torch.int64,device=device)
def absorb(gen,meta,count):
    n=meta.token_ids.numel()
    assert ring is not None and n<=4096 and meta.starts.numel()==1
    _absorb[(1,)](ring,gen,meta.starts,count,meta.token_ids,n,triton.next_power_of_2(n),4096)
def predict(gen,before,candidates,drafts,valid):
    assert candidates.shape[0]==1
    conf=torch.empty_like(drafts,dtype=torch.float32)
    _match[(1,)](ring,gen,before,candidates,drafts,valid,conf,drafts.shape[1],4096)
    return conf
