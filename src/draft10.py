import ctypes as C,torch,os
from pathlib import Path
from functools import lru_cache
from safetensors import safe_open
from ada import cuda,P,ok
from ada_weights import IndependentScratch,AdaWeights
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
def bits():
 b=int(os.getenv('DBITS','1'))
 assert b in (1,2)
 return b
def load(layer,rank,device):
 b=bits();z={}
 path=Path(os.environ['ARENA'])/f'dspark10b{b}/l{layer}r{rank}.safetensors'
 with safe_open(path,'pt',device='cpu') as f:
  assert f.metadata()==dict(layer=str(layer),rank=str(rank),bits=str(b))
  for k in f.keys():
   v=f.get_tensor(k)
   assert v.shape==((128,46080) if k.endswith('s') else (128,46080,b*2))
   if k.endswith('s') and os.getenv('ADA_SC12')=='1':
    import sc12
    assert b==1
    v=sc12.pack(v)
   z[k]=persistent_empty(tuple(v.shape),v.dtype,device).copy_(v)
   kind=C.c_uint()
   ok(cuda.cuPointerGetAttribute(C.byref(kind),2,P(z[k].data_ptr())))
   assert kind.value==2 and z[k].device.index==torch.cuda.current_device()
   if v.is_floating_point():record_numeric_tensor(z[k])
 assert len(z)==6
 print('DSPARK_REAL10',rank,layer,b,sum(t.nbytes for t in z.values()),flush=True)
 return AdaWeights(z)
@lru_cache
def module(dev,b,compressed,mode):
 m=P()
 ok(cuda.cuModuleLoad(C.byref(m),str((Path(__file__).parent/(mode+'.cubin')) if mode else (Path(__file__).parent.parent/('draft12b1.cubin' if compressed else f'draft10b{b}.cubin'))).encode()))
 if mode:print("DRAFT19",dev,mode,flush=True)
 d={}
 for name in ('up','down'):
  f=P();ok(cuda.cuModuleGetFunction(C.byref(f),m,name.encode()));d[name]=f
 return m,d
def run(z,x,ids,weights,dest19=None):
 t=x.numel()//5120
 x=x.contiguous();ids=ids.int().contiguous();weights=weights.float().contiguous()
 assert ids.numel()==t*3 and weights.numel()==t*3 and x.dtype==torch.bfloat16 and z['w1'].shape[-1]==2*bits()
 mode=os.getenv('DRAFT19','')
 nw=int(mode[3]) if mode else 8
 if mode:assert bits()==1 and z['w1s'].dtype==torch.uint8
 d=module(x.device,bits(),z['w1s'].dtype==torch.uint8,mode)[1]
 def launch(k,n,m,*args):
  p=[P(q.data_ptr()) for q in args]
  ptrs=(P*len(p))(*(C.addressof(v) for v in p))
  ok(cuda.cuLaunchKernel(d[k],n*8//nw,m,1,32*nw,1,1,0,P(torch.cuda.current_stream(x.device).cuda_stream),ptrs,None))
 h=torch.empty((3*t,576),device=x.device,dtype=x.dtype)
 out=dest19 if dest19 is not None else torch.empty_like(x)
 launch('up',72,3*t,z['w1'],z['w1s'],z['w3'],z['w3s'],ids,x,h)
 launch('down',640,t,z['w2'],z['w2s'],ids,weights,h,out)
 return out
class Draft10:
 plan=IndependentScratch()
 integrated_routing=False
 ada265=True
 def __init__(self,source,experts,ids,weights,output,**kw):
  self.z=experts.data
  self.bound=(source,ids,weights,output)
  module(source.device,bits(),self.z['w1s'].dtype==torch.uint8,os.getenv('DRAFT19',''))
 def functional(self,*,session):
  self.bound=None
  return self
 def __call__(self,source=None,ids=None,weights=None,**kw):
  out=kw.get('output')
  if source is None:source,ids,weights,out=self.bound
  assert not kw.get('skip_zero_scatter') and not kw.get('return_scale_storage')
  direct=out is not None and out.is_contiguous() and out.shape==source.shape and out.dtype==source.dtype and out.device==source.device
  result=run(self.z,source,ids,weights,out if direct else None)
  return out if direct else result if out is None else out.copy_(result)
