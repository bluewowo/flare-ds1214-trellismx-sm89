from pathlib import Path
import os, time, json, ctypes as C
import torch,numpy as np
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from b12x.testing.reference.trellismx_moe import rank_local_coupled_signs
from b12x.moe._shared.kernels.npk_state_law import npk_decode_states_reference
from functools import lru_cache
here=Path(__file__).resolve().parent
src=Path(os.environ['SRC'])
base=Path(os.environ['BASE'])
out=Path(os.getenv('PACKED',str(here/'packed')))
lib=C.CDLL(str(here/'libscale.so'))
for fn in (lib.encode,lib.verify):
 fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p];fn.restype=C.c_int
def encode(s):
 s=s.contiguous().view(-1)
 assert s.dtype==torch.uint8 and s.numel()%128==0
 planes=torch.empty((s.numel()//128,9),dtype=torch.int32)
 exc=torch.empty_like(s)
 args=(s.data_ptr(),s.numel(),planes.data_ptr(),exc.data_ptr())
 n=lib.encode(*args)
 assert n>=0 and lib.verify(*args)==0,n
 return planes,exc[:max(n,1)].clone()
@lru_cache
def lut():
 q=torch.arange(65536,dtype=torch.int32)
 return torch.stack([npk_decode_states_reference(q,alphabet=i).view(torch.float8_e4m3fn).half() for i in ('e2m1','e4m3')])
@lru_cache
def signs(draw):
 return rank_local_coupled_signs(intermediate=2304,rank=0,world_size=1,draw=draw)
def scales(f,p,cols):
 base=f.get_tensor(p+'_scale_csf_base').numpy()
 plane=f.get_tensor(p+'_scale_csf_bitplane').numpy()
 vals=f.get_tensor(p+'_scale_csf_exceptions').numpy()
 pos=f.get_tensor(p+'_scale_csf_exc_index').numpy()
 assert pos.dtype==np.uint32 and pos.size==vals.size
 z=np.unpackbits(plane,axis=1,bitorder='little')[:,:cols].copy()
 z+=base.reshape(-1,1)
 z.reshape(-1)[pos]=vals
 return torch.from_numpy(z)
rates=['k2','p25','k3','k4']
words=[16,20,24,32]
def load_layer(layer,half):
 p=src/'trellismx_tp2'/f'layer-{layer:03d}-rank-{half}.safetensors'
 with safe_open(str(p),framework='pt',device='cpu') as f:
  m=f.metadata()
  assert (m['layer'],m['rank'],m['alphabet'],m['law'],m['local_intermediate_size'],m['num_experts'],m['hidden_size'])==(str(layer),str(half),'hybrid','procedural-npk','1152','384','5120')
  assert (int(m['pair_mix_multiplier']),int(m['pair_mix_increment']))==(1664525,1013904223)
  d={k:f.get_tensor(k) for k in f.keys() if '_csf_' not in k}
  d['scale13']=scales(f,'w13',160).view(384,2,1152,160)
  d['scale2']=scales(f,'w2',36).view(384,5120,36)
  return d
def partition(layer,ranks):
 # Each source rank holds nine H128 blocks per expert. Alternate which sibling gets five.
 # Pair within each rate so bytes are balanced. Odd tails use greedy byte accounting.
 cost=[0,0]; result={}
 for e in sorted(range(len(ranks)),key=lambda e:-words[int(ranks[e])]):
  w=words[int(ranks[e])]
  i=(layer%2 if cost[0]==cost[1] else int(cost[0]>cost[1]))
  result[e]=640 if i==0 else 512
  cost[i]+=w
 return result
def pack(layer,rank,d,subset=None):
 half=rank//2; split=partition(layer,d['expert_rate_u8'])
 desc=torch.zeros(384,4,dtype=torch.int32)
 pre=torch.zeros(384,3,640,dtype=torch.float16)
 sgn=torch.zeros(384,3,640,dtype=torch.float16)
 keep=list(range(384)) if subset is None else subset
 total=sum(split[e] if not rank%2 else 1152-split[e] for e in keep)
 stream=torch.empty(sum((split[e] if not rank%2 else 1152-split[e])*3*20*words[int(d['expert_rate_u8'][e])] for e in keep),dtype=torch.int32)
 sc=torch.empty(total*3*160,dtype=torch.uint8)
 pos=si=0
 for e in keep:
  r=int(d['expert_rate_u8'][e]); name=rates[r];slot=int(d['expert_slot_u16'][e])
  a,b=(0,split[e]) if rank%2==0 else (split[e],1152)
  n=b-a;u=slice(a//16,b//16);g=half*1152+a
  desc[e]=torch.tensor([pos,si,n,r])
  v=d['intermediate_scales_fp16'][e].view(3,1152)[:,a:b]
  pre[e,:,:n]=v
  sign=signs(int(d['coupled_sign_draw_u8'][e]))
  sgn[e].view(-1)[:2*n]=sign[2*g:2*(g+n)]
  sgn[e,2,:n]=sign[4608+g:4608+g+n]
  for j in range(3):
   mat=d['w13_trellis_'+name][j,slot,:,u,:] if j<2 else d['w2_trellis_'+name][slot,u,:,:]
   k=mat.transpose(0,1).contiguous().view(torch.int32).view(-1)
   assert k.numel()==n*20*words[r]
   stream[pos:pos+k.numel()]=k;pos+=k.numel()
   plane=d['scale13'][e,1-j,a:b,:] if j<2 else d['scale2'][e,:,a//32:b//32]
   q=plane.reshape(-1,16,plane.shape[1]).transpose(1,2).contiguous().view(-1)
   assert q.numel()==n*160
   sc[si:si+q.numel()]=q;si+=q.numel()
 assert pos==stream.numel() and si==sc.numel()
 planes,exc=encode(sc)
 return dict(desc=desc,payload=stream,planes=planes,exc=exc,mid=pre,sign=sgn,suh=d['gate_up_suh_fp16'].clone(),svh=d['down_svh_fp16'].clone(),table=lut().clone())
def export(layer,half):
 out.mkdir(exist_ok=True,parents=True)
 d=load_layer(layer,half)
 for rank in range(2*half,2*half+2):
  dst=out/f'l{layer:02d}r{rank}.safetensors'
  if dst.exists():continue
  z=pack(layer,rank,d)
  tmp=dst.with_suffix('.tmp')
  save_file(z,str(tmp),metadata=dict(layer=str(layer),rank=str(rank),layout='ada265-v1'))
  tmp.rename(dst)
  print(time.ctime(),dst.name,dst.stat().st_size,flush=True)
if __name__=='__main__':
 import sys
 for arg in sys.argv[1:]:export(*map(int,arg.split(',')))
