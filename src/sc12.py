import numpy as np,torch
def pack(x):
 assert x.shape==(128,46080) and x.dtype==torch.float16 and x.device.type=='cpu'
 raw=x.view(torch.int16).numpy().view(np.uint16)
 lut=np.empty((128,224),np.uint16)
 enc=np.empty(raw.shape,np.uint8)
 for i,v in enumerate(raw):
  hist=np.bincount(v,minlength=65536)
  lut[i]=np.argpartition(hist,-224)[-224:]
  table=np.full(65536,224,np.uint8);table[lut[i]]=np.arange(224,dtype=np.uint8)
  enc[i]=table[v]
 mask=enc==224
 extra=raw[mask]
 ends=mask.reshape(-1,32).cumsum(1,dtype=np.uint8)
 enc[mask]=223+ends.reshape(raw.shape)[mask]
 offsets=ends[:,-1].cumsum(dtype=np.uint32)
 offsets-=ends[:,-1]
 p=np.concatenate([lut.view(np.uint8).ravel(),enc.ravel(),offsets.view(np.uint8),extra.view(np.uint8)])
 decoded=lut[np.arange(128)[:,None],enc.clip(max=223)]
 i=np.flatnonzero(mask)
 decoded[mask]=extra[(offsets[i//32]+enc[mask])-224]
 assert np.array_equal(decoded,raw)
 return torch.from_numpy(p)
