import ctypes as c
from pathlib import Path
import torch
lib=c.CDLL(str(Path(__file__).resolve().with_name("scale09.so")))
for func in [lib.compact09,lib.verify09]:
 func.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_void_p,c.c_int]
 func.restype=c.c_int
def convert(p,e):
 assert p.is_contiguous() and e.is_contiguous() and p.dtype==torch.int32 and e.dtype==torch.uint8 and p.shape[1]==9 and p.device.type==e.device.type=='cpu'
 m=p.shape[0]
 w=torch.empty((m,5),dtype=torch.int32);t=torch.empty(m*8,dtype=torch.int32)
 args=p.data_ptr(),e.data_ptr(),e.numel(),m,w.data_ptr(),t.data_ptr()
 n=lib.compact09(*args,t.numel())
 if n<0:raise ValueError(('compact',n))
 rc=lib.verify09(*args,n)
 if rc:raise ValueError(('verify',rc))
 return w,t[:max(n,1)].view(torch.uint8)
if __name__=='__main__':
 import os
 from safetensors import safe_open
 torch.set_num_threads(1)
 r=int(os.environ['CRANK'])
 old=new=count=0
 for i in range(40):
  with safe_open(os.environ['PACKED']+f'/l{i:02d}r{r}.safetensors','pt',device='cpu') as f:
   p,e=[f.get_tensor(k) for k in ('planes','exc')]
   w,t=convert(p,e)
   old+=p.nbytes+e.nbytes;new+=w.nbytes+t.nbytes;count+=len(w)*128
   if i%10==9:print('ROUNDTRIP',r,i+1,count,old,new,round((old-new)/2**20,3),flush=True)
