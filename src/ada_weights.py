import os,torch
from pathlib import Path
from dataclasses import dataclass
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open
import ada

@weight_container(('data',))
@dataclass(frozen=True)
class AdaWeights:
 data: dict
 ada265 = True

def host_layers():
 n=int(os.getenv('ADA_HOST_LAYERS','0'))
 if n!=0:raise ValueError("CPU expert storage prohibited")
 return range(40-n,40)
_shared08={}
def load(layer,rank,device):
 p=Path(os.environ['PACKED'])/f'l{layer:02d}r{rank}.safetensors'
 z={}
 with safe_open(str(p),'pt',device='cpu') as f:
  m=f.metadata()
  assert m['layout']=='ada265-v1' and int(m['layer'])==layer and int(m['rank'])==rank
  compressed={}
  if os.getenv('ADA_CS09')=='1':
   from compact09 import convert
   compressed['planes'],compressed['exc']=convert(f.get_tensor('planes'),f.get_tensor('exc'))
  for k in sorted(f.keys()):
   v=compressed[k] if k in compressed else f.get_tensor(k)
   if k=='table':v=ada.convert(v)
   key=(str(device),rank,k)
   if os.getenv("ADA_SHARE08")=="1" and k in ('sign','table'):
    if k=='sign':
     lens=f.get_tensor('desc')[:,2:3]
     idx=torch.arange(1920)[None,:]
     assert ((lens==512)|(lens==640)).all()
     valid=(idx<2*lens)|((idx>=1280)&(idx<1280+lens))
     if not torch.equal(v.reshape(384,1920),valid.to(v.dtype)):raise ValueError("Not identity sign")
     # aq_mid excludes the padded subtiles using desc.z before it reads either segment.
     v=torch.ones_like(v)
    if key not in _shared08:
     _shared08[key]=(persistent_empty(tuple(v.shape),v.dtype,device).copy_(v),v.clone())
    z[k],reference=_shared08[key]
    assert torch.equal(v,reference)
    if layer==39:del _shared08[key]
   else:
    z[k]=persistent_empty(tuple(v.shape),v.dtype,device).copy_(v)
   import ctypes as C
   memtype=C.c_uint()
   ada.ok(ada.cuda.cuPointerGetAttribute(C.byref(memtype),2,C.c_void_p(z[k].data_ptr())))
   if memtype.value!=2 or z[k].device.index!=torch.cuda.current_device():
    raise RuntimeError(f"nonlocal expert {layer} {rank} {k} type={memtype.value}")
   if v.is_floating_point():record_numeric_tensor(z[k])
 assert set(z)=={'desc','payload','planes','exc','mid','sign','suh','svh','table'}
 print("RESIDENT_EXPERT",rank,layer,len(z),sum(t.nbytes for t in z.values()),flush=True)
 return AdaWeights(z)
class IndependentScratch:
 # Allocated by ada.run on the graph stream. Never aliases the shared b12x arena.
 scratch_nbytes=0
 def memory_requirements(self):return self
class AdaRouted:
 plan=IndependentScratch()
 integrated_routing=False
 ada265=True
 def __init__(self,source,experts,ids,weights,output,**kw):
  self.z=experts.data
  self.bound=(source,ids,weights,output)
  ada.module(source.device)
 def functional(self,*,session):
  self.bound=None
  return self
 def __call__(self,source=None,ids=None,weights=None,**kw):
  out=kw.get('output')
  if source is None:source,ids,weights,out=self.bound
  assert source.dtype==torch.bfloat16 and source.shape[-1]==5120
  assert ids.shape[-1]==6 and ids.numel()==source.numel()//5120*6
  assert not kw.get('skip_zero_scatter') and not kw.get('return_scale_storage')
  direct=source.numel()<=31*5120 and out is not None and out.is_contiguous() and out.shape==source.shape and out.dtype==source.dtype and out.device==source.device
  res=ada.run(self.z,source.reshape(-1,5120).contiguous(),ids.reshape(-1,6),weights.reshape(-1,6),dest19=out.view(-1,5120) if direct else None).view_as(source)
  return out if direct else res if out is None else out.copy_(res)
