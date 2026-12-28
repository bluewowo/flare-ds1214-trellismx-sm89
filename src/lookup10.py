import ctypes as c, torch, numpy as np
from functools import lru_cache
from pathlib import Path
from ada import cuda,P,ok
from ignition.preparation.persistent import persistent_empty
@lru_cache
def kernel(dev):
 m=P();f=P()
 ok(cuda.cuModuleLoad(c.byref(m),str(Path(__file__).with_name('lookup10.cubin')).encode()))
 ok(cuda.cuModuleGetFunction(c.byref(f),m,b'fetch10'))
 return m,f
def fetch(w,ids,live,out):
 assert w.shape==(129280,1280) and w.dtype==torch.uint8 and w.is_contiguous()
 assert ids.dtype in (torch.int32,torch.int64) and ids.is_contiguous()
 assert live is None or (live.dtype==torch.int32 and live.numel()>=1)
 assert out.shape==(ids.numel(),1280) and out.dtype==torch.bfloat16 and out.stride(1)==1 and out.stride(0)>=1280
 a=[P(w.data_ptr()),P(ids.data_ptr()),P(live.data_ptr() if live is not None else 0),P(out.data_ptr()),c.c_int(ids.dtype==torch.int64),c.c_int(out.stride(0))]
 args=(P*6)(*(c.addressof(t) for t in a))
 ok(cuda.cuLaunchKernel(kernel(w.device)[1],ids.numel(),1,1,256,1,1,0,P(torch.cuda.current_stream(w.device).cuda_stream),args,None))
 return out
def pack(raw):
 assert raw.shape==(129280,1280) and raw.dtype==torch.bfloat16
 n=raw.shape[0];x=raw.view(torch.int16).cpu().numpy().view(np.uint16)
 packed=np.empty((n,1920),np.uint8);offsets=np.zeros(n+1,np.uint32);extra=[]
 for j in range(0,n,4096):
  v=x[j:j+4096];dst=packed[j:j+4096]
  dst[:,:1280]=(v&127)|((v>>8)&128)
  e=((v>>7)&255)-112
  ii,kk=np.nonzero(e>15)
  offsets[1+j:1+j+len(v)]=np.bincount(ii,minlength=len(v))
  extra.append((kk.astype(np.uint32)<<16)|v[ii,kk])
  e &=15
  dst[:,1280:]=e[:,0::2]|(e[:,1::2]<<4)
 np.cumsum(offsets,out=offsets)
 data=np.concatenate([packed.ravel(),offsets.view(np.uint8),np.concatenate(extra).view(np.uint8)])
 assert data.size<raw.nbytes and data.size==n*1920+(n+1+int(offsets[-1]))*4
 whole=persistent_empty((len(data),),torch.uint8,raw.device).copy_(torch.from_numpy(data))
 w=whole[:n*1280].view(n,1280)
 w._lookup_storage=whole
 for j in range(0,n,2048):
  ids=torch.arange(j,min(n,j+2048),device=w.device,dtype=torch.int32)
  y=torch.empty((ids.numel(),1280),dtype=raw.dtype,device=w.device)
  assert torch.equal(fetch(w,ids,None,y).view(torch.int16),raw[j:j+2048].view(torch.int16))
 ids=torch.tensor([2,0,-1,4],device=w.device,dtype=torch.int64)
 y=torch.empty((4,1280),dtype=raw.dtype,device=w.device)
 fetch(w,ids,torch.tensor([2],device=w.device,dtype=torch.int32),y)
 assert torch.equal(y[:2],raw[[2,0]]) and y[2:].count_nonzero()==0
 print("EXACT_EMBED10",torch.cuda.current_device(),n,raw.nbytes,whole.nbytes,int(offsets[-1]),flush=True)
 return w
