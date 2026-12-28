import ctypes as C,socket,time,array,os,torch
from pathlib import Path
from ada import ok
keep=[]
def share(raw,rank):
 assert raw.shape==(129280,256) and raw.dtype==torch.bfloat16 and raw.is_contiguous()
 assert rank==torch.cuda.current_device()
 root=Path(os.environ['ADA_IPC'])
 assert root.is_dir() and root.stat().st_mode&0o077==0
 lib=C.CDLL('./libvmm12.so')
 fd=C.c_int(-1)
 ok(lib.make12(C.byref(fd)))
 def wait(pred):
  end=time.monotonic()+120
  while not pred():
   if time.monotonic()>end:raise TimeoutError('VMM peer rendezvous')
   time.sleep(.04)
 def barrier(stage):
  (root/f'{stage}{rank}').touch()
  wait(lambda:all((root/f'{stage}{i}').exists() for i in range(4)))
 paths=[str(root/f'vm{i}') for i in range(4)]
 fds=[-1]*4;fds[rank]=fd.value
 try:
  with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sk:
   sk.settimeout(100);sk.bind(paths[rank]);barrier('bound')
   for j in range(4):
    if j!=rank:sk.sendmsg([bytes([rank])],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',[fd.value]))],0,paths[j])
   for _ in range(3):
    data,anc,flags,addr=sk.recvmsg(4,socket.CMSG_SPACE(4))
    assert len(anc)==1 and anc[0][:2]==(socket.SOL_SOCKET,socket.SCM_RIGHTS) and len(data)==1
    r=data[0];assert addr==paths[r] and fds[r]<0
    fds[r]=array.array('i',anc[0][2])[0]
  Path(paths[rank]).unlink()
  ptr=C.c_uint64(0)
  ok(lib.share12((C.c_int*4)(*fds),C.byref(ptr)))
 finally:
  for f in fds:
   if f>=0:os.close(f)
 st=torch._C._construct_storage_from_data_pointer(ptr.value,raw.device,raw.nbytes)
 w=torch.empty(0,dtype=raw.dtype,device=raw.device).set_(st,0,tuple(raw.shape))
 a=rank*32768;b=min(a+32768,len(w))
 w[a:b].copy_(raw[a:b]);torch.cuda.synchronize();barrier('fill')
 assert torch.equal(w.view(torch.int16),raw.view(torch.int16))
 barrier('verified');keep.append(w)
 print('MARKOV12',rank,a,b,raw.nbytes,16<<20,'exact',flush=True)
 return w
if __name__=='__main__':
 r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r)
 t=torch.arange(129280*256,dtype=torch.int32,device='cuda').to(torch.int16).view(torch.bfloat16).view(-1,256)
 share(t,r)
