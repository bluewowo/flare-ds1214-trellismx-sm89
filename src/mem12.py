from pathlib import Path
import torch,os,collections,json
def begin(rank):
 if rank==0 and os.getenv('M12')=='1':
  torch.cuda.memory._record_memory_history(enabled='state',context='state',stacks='python',max_entries=1000)
def probe(stage,device):
 if torch.cuda.current_device()!=0 or os.getenv('M12')!='1':return
 a=[]
 for s in torch.cuda.memory_snapshot():
  if s['device']!=0:continue
  group=list(s.get('segment_pool_id',[]))
  blocks=[]
  for b in s['blocks']:
   frames=[Path(z['filename']).name+':'+str(z['line'])+':'+z['name'] for z in b.get('frames',[]) if 'torch/' not in z['filename']][:8]
   blocks.append([b['size'],b['state'],b['requested_size'],frames])
  a.append([group,s['total_size'],s['allocated_size'],s['active_size'],blocks])
 print('ALLOC12',stage,len(a),sum(s[1] for s in a)>>20,sum(s[2] for s in a)>>20,flush=True)
 Path(os.environ["ADA_IPC"],stage+'.json').write_text(json.dumps(a))
 if stage=='before':torch.cuda.memory._record_memory_history(enabled=None)
