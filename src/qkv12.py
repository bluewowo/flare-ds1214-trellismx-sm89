"""Experimental TP4-only, rank-local projection with BF16 column concatenation."""
import os,torch
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.collectives import PreparedAllGather, create_all_gather_runtime
from ignition.preparation.examples import declaration_tensor
channel=None
def initialize(cfg,group,dev,coordinator,core):
 global channel
 assert len(cfg.devices)==4 and cfg.prefill_chunk_size in ((512,1024,2048) if __import__('os').getenv('ADA_PIPE14')=='1' else (512,1024)) and not cfg.compile_decoder
 assert channel is None
 runtime=create_all_gather_runtime(group,dev,max_rows=cfg.prefill_chunk_size,columns=1792,ipc=core.peer_storage)
 channel=(runtime,coordinator)
 print('QKV12 ready',torch.cuda.current_device(),flush=True)
def load(loader,attn):
 assert loader.shard.world_size==4
 r=loader.shard.rank; start=r*448; stop=start+448
 names=[]; rows=[]
 for path,a,b in (('.wq_a',0,1280),('.wkv',1280,1792)):
  if stop>a and start<b:
   names.append(attn+path)
   rows.append((max(a,start)-a,min(b,stop)-a))
 assert sum(j-i for i,j in rows)==448
 return loader.load_linear_group(tuple(names),row_ranges=tuple(rows))
class Shard(QuantizedProjection):
 def __init__(self,source,weight,output,**kw):
  assert output.shape==(source.shape[0],1792) and output.is_contiguous() and output.dtype==torch.bfloat16
  local=declaration_tensor(kw['examples'],'qkv12.partial',(source.shape[0],448),output.dtype,output.device)
  super().__init__(source,weight,local,**kw)
  runtime,coordinator=channel
  self.col12=PreparedAllGather(local,output,runtime=runtime,session=kw['session'],coordinator=coordinator,name=kw['name']+'.columns12')
 def functional(self,*,session,release_weight=False):
  self.col12.functional(session=session)
  return super().functional(session=session,release_weight=release_weight)
 def __call__(self,source,output=None,**kw):
  return self.col12(super().__call__(source,**kw),output=output)
