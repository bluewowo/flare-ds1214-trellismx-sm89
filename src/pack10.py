import torch,ctypes as c,os,json,time
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_num_threads(3)
root=Path(os.environ['ARENA'])/'clean'
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
lib=c.CDLL('./pack10.so');p=c.c_void_p;i=c.c_int
lib.compress.argtypes=[p,p,i,i,p,p,i];lib.compress.restype=i
def shard(w,sc,rank,down):
 j=rank*576
 if down:return w[:,j//2:j//2+288].contiguous(),sc[:,j//32:j//32+18].contiguous()
 return w[j:j+576],sc[j:j+576]
def make(b):
 out=root.parent/f'dspark10b{b}'
 out.mkdir(mode=0o700,exist_ok=True)
 for l in range(3):
  filename=root/index[f'mtp.{l}.ffn.experts.0.w1.weight']
  print(time.ctime(),filename,flush=True)
  blocks=[{} for _ in range(4)]
  with safe_open(str(filename),'pt',device='cpu') as f:
   for proj in ('w1','w3','w2'):
    down=proj=='w2';n=5120*576//64
    for d in blocks:
     d[proj]=torch.empty((128,n,2*b),dtype=torch.int32)
     d[proj+'s']=torch.empty((128,n),dtype=torch.float16)
    for e in range(128):
     name=f'mtp.{l}.ffn.experts.{e}.{proj}.'
     w=f.get_tensor(name+'weight').view(torch.uint8);sc=f.get_tensor(name+'scale').view(torch.uint8)
     assert w.shape==( (5120,1152) if down else (2304,2560) )
     for rank,d in enumerate(blocks):
      x,y=shard(w,sc,rank,down)
      assert x.is_contiguous() and y.is_contiguous() and x.numel()==n*32 and y.numel()==n*2
      bad=lib.compress(x.data_ptr(),y.data_ptr(),x.shape[0],x.shape[1]*2,d[proj][e].data_ptr(),d[proj+'s'][e].data_ptr(),b)
      if bad:raise ValueError((name,bad))
    print('packed',l,proj,flush=True)
  for r,d in enumerate(blocks):
   path=out/f'l{l}r{r}.safetensors'
   save_file(d,str(path)+'.part',metadata=dict(rank=str(r),layer=str(l),bits=str(b)))
   os.replace(str(path)+'.part',path)
print('begin')
make(int(os.getenv('DBITS','1')))
print('DONE')
