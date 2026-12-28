# Capture CPU-side allocation events once. No tensor contents, kernel changes or CUDA synchronization.
import torch,os,json
from pathlib import Path
def start():
 torch.cuda.memory._record_memory_history(enabled='all',context='alloc',stacks='python',max_entries=80000)
def finish():
 tr=torch.cuda.memory._snapshot()['device_traces'][0]
 torch.cuda.memory._record_memory_history(enabled=None)
 a=[]
 for b in tr:
  if b.get('action') not in ('alloc','free_requested','free_completed') or b['size']<65536:continue
  frames=[Path(z['filename']).name+':'+str(z['line'])+':'+z['name'] for z in b.get('frames',[]) if 'torch/' not in z['filename']][:4]
  a.append((b['action'],b['addr'],b['size'],frames))
 Path(os.environ['ADA_IPC'],'alloc15.json').write_text(json.dumps(a))
 print('TRACE15',len(tr),len(a),flush=True)
