"""Experimental CUDA IPC, debug-serve only. All dense vision matrices stay BF16."""
import ctypes as C, os, time, math, torch
from pathlib import Path
from ada import cuda,ok,P
class Handle(C.Structure):
 _fields_=[("data",C.c_byte*64)]
keep=[]
def load(loader,shard,device):
 if os.getenv("ADA_VHOST")=="1":
  import host08
  return host08.load(loader,shard,device)
 r=shard.rank
 assert shard.world_size==4
 root=Path(os.environ['ADA_IPC'])
 assert root.is_dir() and root.stat().st_mode&0o077==0
 names=[k for k in loader._sources if k.startswith(('vision.','aligner.','image_'))]
 sizes={k:math.prod(loader._sources[k].shape)*2 for k in names if len(loader._sources[k].shape)==2 and k.endswith('.weight')}
 assert len(sizes)==131, len(sizes)
 totals=[0]*4
 plan={}
 for k in sorted(sizes,key=lambda k:(-sizes[k],k)):
  i=totals.index(min(totals))
  plan[k]=(i,totals[i])
  totals[i]+=(sizes[k]+255)//256*256
 def ready(tag,content):
  f=root/f'{tag}{r}'
  f.with_suffix('.tmp').write_bytes(content)
  f.with_suffix('.tmp').replace(f)
  until=time.monotonic()+150
  while not all((root/f'{tag}{j}').exists() for j in range(4)):
   if time.monotonic()>until:raise TimeoutError((tag,r))
   time.sleep(.05)
 ptrs=[P() for j in range(4)]
 ok(cuda.cuMemAlloc_v2(C.byref(ptrs[r]),C.c_size_t(totals[r])))
 handle=Handle()
 ok(cuda.cuIpcGetMemHandle(C.byref(handle),ptrs[r]))
 ready('mem',bytes(handle))
 for j in range(4):
  if j!=r:
   h=Handle.from_buffer_copy((root/f'mem{j}').read_bytes())
   ok(cuda.cuIpcOpenMemHandle_v2(C.byref(ptrs[j]),h,1))
 keep.append(ptrs)
 result={}
 for k in names:
  if k not in plan:
   result[k]=loader.load_tensor(k)
   continue
  j,offset=plan[k]
  s=loader._sources[k]
  assert s.dtype==torch.bfloat16
  storage=torch._C._construct_storage_from_data_pointer(ptrs[j].value+offset,torch.device(device),sizes[k])
  v=torch.empty(0,dtype=torch.bfloat16,device=device).set_(storage,0,tuple(s.shape))
  if j!=r and os.getenv("ADA_STAGE_VISION","1")=="1":v._ada_vision_peer=True
  result[k]=v
  if j==r:
   t=loader.load_tensor(k,temporary=True)
   assert t.dtype==v.dtype and t.shape==v.shape
   v.copy_(t)
   del t
 torch.cuda.synchronize()
 ready('ready',b'1')
 # Compare every peer view to original, one tensor at a time. No CPU inference.
 if os.getenv('ADA_VERIFY')=='1':
  for k in sorted(plan):
   if not torch.equal(result[k],loader.load_tensor(k,temporary=True)):raise ValueError(k)
  ready('verified',b'1')
 torch.cuda.empty_cache()
 print("VISION_GPU",r,totals[r],sum(totals),len(plan),len(result),os.getenv('ADA_VERIFY'),flush=True)
 return result
