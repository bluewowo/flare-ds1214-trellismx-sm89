import ctypes as C
import torch,os
from pathlib import Path
from functools import lru_cache
from safetensors.torch import load_file
here=Path(__file__).resolve().parent
P=C.c_void_p
cuda=C.CDLL('libcuda.so.1')
def ok(status):
 if status:raise RuntimeError(f'Driver status {status}')
@lru_cache
def loadmodule(device,variant):

 assert torch.cuda.get_device_capability(device)==(8,9)
 if os.getenv("ADA_CS09")=="1":variant+=".z09"
 m=P()
 if os.getenv("ADA_PP14"):print("KERNEL14",device,variant,flush=True)
 ok(cuda.cuModuleLoad(C.byref(m),str((here if (here/(variant+".cubin")).exists() else here.parent)/(variant+'.cubin')).encode()))
 result={}
 for name in (('input','gate','mid','down','sum','groups') if variant.startswith('group') else ('input','gate','mid','down','sum')):
  f=P();ok(cuda.cuModuleGetFunction(C.byref(f),m,('aq_'+name).encode()))
  result[name]=f
 if variant.startswith('group17a'):
  f=P();ok(cuda.cuModuleGetFunction(C.byref(f),m,b'aq_sort'))
  result['sort']=f
 return m,result
variant=os.getenv("ADA_KERNEL","ada265")
rows=int(os.environ.get("ADA_GROUP","0"))
if rows not in (0,2,4,8,16,24,32):raise ValueError("Unsupported group width")
def group_variant():
 return "group"+(os.getenv("ADA_MMA","") or str(rows))
def multicode(r):
 if r>=24 and os.getenv("CODE17"):return os.environ["CODE17"]
 if os.getenv("ADA_PACK15")=="1" and r>=16:return f"group15r{r}u4"
 if os.getenv("ADA_PP14") and r>=16:return f'group14r{r}u4'
 return f'grouppair{r}u4w8' if os.getenv('ADA_PAIR_PP')=='1' else f'groupm{r}u2w8'
def module(device):
 for v in set(os.getenv("ADA_D19","").split(",")):
  if v and v!="old":loadmodule(device,v)
 if rows:loadmodule(device,group_variant())
 if os.getenv('ADA_AUTO')=='1':
  for r in (8,16,int(os.getenv('ADA_PP14','24'))): loadmodule(device,multicode(r))
 if os.getenv("ADA_PAIR14"):loadmodule(device,'groupduo'+os.environ["ADA_PAIR14"])
 return loadmodule(device,variant)
def warp():
 return (8,8,0) if variant=='ada265' else tuple(map(int,variant.split('-')[-3:])) if variant.startswith('s') else tuple(map(int,variant[1:].split('-')))
def convert(table):
 if warp()[2]!=1:return table
 v=(table[0]*2).to(torch.int8)
 assert torch.equal(v.float()*.5,table[0].float())
 a=table.clone()
 a[0].view(torch.int8)[:65536].copy_(v)
 return a
captures15={}
def run(z,x,ids,weights,debug=False,events=None,dest19=None):
 assert x.shape[-1]==5120 and x.dtype==torch.bfloat16 and x.is_contiguous()
 T,K=ids.shape;N=T*K
 if T==2048 and os.getenv('ADA_PIPE14')=='1':
  return torch.cat([run(z,x[i:i+1024],ids[i:i+1024],weights[i:i+1024]) for i in (0,1024)],0)
 if not debug and T>256 and os.getenv('ADA_MICRO','0')=='1':
  pieces=[run(z,x[i:i+256],ids[i:i+256],weights[i:i+256]) for i in range(0,T,256)]
  return torch.cat(pieces,0)
 assert T==x.shape[0] and N<=65535 and weights.shape==ids.shape
 ids=ids.int().contiguous()
 weights=weights.float().contiguous()
 dev=x.device
 grouped=rows and 32<=T<=1024 and (variant in ("v8-8-2","s24-8-8-2") or variant.startswith("sF"))
 width=rows
 code=group_variant() if grouped else variant
 if grouped and os.getenv('ADA_AUTO')=='1':
  width=int(os.getenv("ADA_PP14","24")) if T>=1024 else int(os.getenv("ADA_SPLIT15","16")) if T>=512 else 8
  code=multicode(width)
 if 8<=T<32 and os.getenv('ADA_PAIR14'):
  grouped=True; width=4 if os.environ["ADA_PAIR14"] in ("q2","q4") else 2; code="groupduo"+os.environ["ADA_PAIR14"]
 pick=os.getenv('ADA_D19','').split(',')
 fast19=pick[min(len(pick)-1,0 if T==1 else 1 if T<8 else 2)]
 if T>=32 or fast19 in ('old',''):fast19=''
 if fast19:
  assert T>0 and K==6 and N<=186 and fast19.startswith("v19")
  code=fast19;grouped=False
 if z['planes'].shape[1]!=(5 if os.getenv('ADA_CS09')=='1' else 9):raise ValueError('scale ABI mismatch')
 if os.getenv("ADA_TRACE15") and T>=1 and dev.index==0 and torch.cuda.is_current_stream_capturing():
  item=(T,code)
  captures15[item]=captures15.get(item,0)+1
  if captures15[item] in (1,2,4,8,12,16,24,32,40,48,64,80,120,160):print("SHAPE15",item,captures15[item],flush=True)
 funcs=loadmodule(dev,code)[1]
 stream=P(torch.cuda.current_stream(dev).cuda_stream)
 def launch(name,n,m,t,*args):
  spec=[P(a.data_ptr()) if isinstance(a,torch.Tensor) else C.c_int(a) for a in args]
  ptrs=(P*len(args))(*(C.addressof(v) for v in spec))
  if events is not None and name in events:events[name].record()
  ok(cuda.cuLaunchKernel(funcs[name],n,m,1,t,1,1,0,stream,ptrs,None))
 shrink=2 if fast19 or code.startswith(("group15r","group17")) else 1
 src=torch.empty((T,5120//shrink),device=dev,dtype=torch.float32)
 fc=torch.empty((N,1280),device=dev,dtype=torch.float16)
 act=torch.empty((N,640//shrink),device=dev,dtype=torch.float32)
 down=torch.empty((N,5120),device=dev,dtype=torch.float16)
 res=dest19 if dest19 is not None else torch.empty_like(x)
 mm=(ids,z['desc'],z['payload'],z['planes'],z['exc'],z['table'])
 if code.startswith('group17a') and code[10] in 'hjl':mm=mm[:-1]+(z['lut18'],)
 if fast19 and code.endswith('l'):mm=mm[:-1]+(z['lut22'],)
 if fast19 and code.endswith('n'):mm=mm[:-1]+(z['nib22'],)
 extra=()
 if grouped:
  if code.startswith("group17a"):
   if not (tcheck17(T,K,width) and int(code[11:])==width and code[10] in 'rstvxybqmhjklp' and code[8:10] in ('11','12','21','88','22','44','84','82')):raise ValueError((T,K,width,code))
   tiles17=(N+385*(width-1))//width
   group=torch.empty((N+(width+2)*tiles17,),device=dev,dtype=torch.int32)
  else:group=torch.empty((N,width),device=dev,dtype=torch.int32)
  launch('groups',1,1,512,ids,group,N)
  extra=(group,)
 if fast19:
  meta24=code.endswith(('a24','b24'))
  swz=code.endswith('b24')
  if swz: raise ValueError('swizzle disabled until padded rows are initialized')
  group=torch.empty((((N+3)//4)*4 if swz else N,12 if meta24 else 8),device=dev,dtype=torch.int32)
  extra=(group,)
  launch('input',10*T+1,1,512,x,z['suh'],src,ids,group,N,*((z['desc'],) if meta24 else ()))
 else:launch('input',10*T,1,512,x,z['suh'],src)
 # At most 385 nonempty buckets (including padding). Extra groups cost ROWS entries each.
 tiles=min(N,(N+385*(width-1))//width) if grouped else N
 gw=dw=int(os.environ['ADA_MMA'][-1]) if grouped and os.getenv('ADA_MMA') else 8
 if grouped and os.getenv('ADA_MMA'):assert rows in (8,16,24,32,40,48,56,64,72,80,96) and gw in (4,8)
 if code.startswith('group17a'):gw,dw=int(code[8]),int(code[9])
 if code.startswith('group17a'):
  assert tcheck17(T,K,width)
  launch('sort',40,tiles,256,src,down,group,N)
  tmp17=down
  extra=(group.view(-1)[N:],)
 launch('gate',80,tiles,32*(int(code[3]) if fast19 else gw if grouped else warp()[0]),*mm,(tmp17 if code.startswith('group17a') else src),fc,K,*extra)
 launch('mid',5,N,256,ids,z['desc'],z['mid'],z['sign'],fc,act,*((group,) if code.startswith('group17a') else ()))
 launch('down',320,tiles,32*(int(code[4]) if fast19 else dw if grouped else warp()[1]),*mm,act,down,K,*extra)
 launch('sum',10,T,512,down,weights,z['svh'],res,K)
 if debug:return res,src,fc,act,down
 return res

def tcheck17(t,k,w):return t in (512,1024) and k==6 and w>=16
