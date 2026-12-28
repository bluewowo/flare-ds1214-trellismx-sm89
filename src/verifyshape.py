import numpy as np,os
from safetensors import safe_open
from pathlib import Path as P
for l in range(40):
 ds=[]
 for r in range(4):
  path=P(os.environ['PACKED'])/f'l{l:02d}r{r}.safetensors'
  with safe_open(str(path),framework='np') as f:
   d=f.get_tensor('desc')
   if d.shape!=(384,4) or not np.isin(d[:,2],[512,640]).all() or d[:,3].min()<0 or d[:,3].max()>3:
    raise ValueError((l,r,'unsupported expert geometry'))
   ds.append(d[:,2:4])
 if not (np.array_equal(ds[0],ds[2]) and np.array_equal(ds[1],ds[3]) and (ds[0][:,0]+ds[1][:,0]==1152).all() and (ds[0][:,1]==ds[1][:,1]).all()):
  raise ValueError((l,'shard mismatch'))
print('GATE24_OK 160 layer-ranks, 61440 expert slices',flush=True)
