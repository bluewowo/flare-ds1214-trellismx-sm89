"""TP4 local router logits. Keep original FP32 outputs, no local top-k."""
import torch
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.collectives import PreparedAllGather,create_all_gather_runtime
from ignition.preparation.examples import declaration_tensor
channel=None
def initialize(cfg,group,dev,coordinator,core):
 global channel
 assert len(cfg.devices)==4 and cfg.prefill_chunk_size in ((512,1024,2048) if __import__('os').getenv('ADA_PIPE14')=='1' else (512,1024)) and not cfg.compile_decoder and channel is None
 channel=(create_all_gather_runtime(group,dev,max_rows=cfg.prefill_chunk_size,columns=2*384,ipc=core.peer_storage),coordinator)
 print('ROUTER12 ready',torch.cuda.current_device(),flush=True)
class Shard(UnquantizedProjection):
 def __init__(self,source,weight,output,*,examples,**kw):
  assert output.shape==(source.shape[0],384) and output.is_contiguous() and output.dtype==torch.float32 and weight.shape==(96,5120)
  local=declaration_tensor(examples,'router12.columns',(source.shape[0],96),output.dtype,output.device)
  super().__init__(source,weight,local,**kw)
  runtime,coordinator=channel
  self.col12=PreparedAllGather(local,output,runtime=runtime,session=kw['session'],coordinator=coordinator,name=kw['name']+'.concat')
 def functional(self,*,session,release_weight=False):
  self.col12.functional(session=session)
  return super().functional(session=session,release_weight=release_weight)
 def __call__(self,source,output=None,**kw):
  return self.col12(super().__call__(source,**kw),output=output)
