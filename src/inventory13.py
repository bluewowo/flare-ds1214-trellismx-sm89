from collections import defaultdict
from dataclasses import is_dataclass,fields
import torch,json,os,re
def audit(model):
 seen=set();items=defaultdict(int)
 def rec(t,path):
  if isinstance(t,torch.Tensor):
   if t.device.type!='cuda':return
   addr=t.untyped_storage().data_ptr()
   if addr in seen:return
   seen.add(addr)
   items[re.sub(r'\b\d+\b','*',path)+' '+str(t.dtype)]+=t.untyped_storage().nbytes()
   return
  if id(t) in seen or t is None or isinstance(t,(int,str,bool,float,type,bytes,torch.device)):return
  seen.add(id(t))
  if isinstance(t,dict):pairs=t.items()
  elif isinstance(t,(tuple,list)):pairs=enumerate(t)
  elif is_dataclass(t):pairs=((f.name,getattr(t,f.name)) for f in fields(t))
  elif hasattr(t,'__dict__'):pairs=vars(t).items()
  else:return
  for k,v in pairs:rec(v,path+'.'+str(k))
 for k in ('embedding','norm','head','layers','draft','vision','replicated_attention'):rec(getattr(model,k),k)
 rank=torch.cuda.current_device()
 print('LEDGER13',rank,sum(items.values()),model.allocated_bytes,flush=True)
 with open(os.environ['ADA_IPC']+f'/ledger{rank}.json','w') as fp:json.dump(items,fp)
