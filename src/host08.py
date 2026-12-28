import torch,ctypes as C,os,math
from ada import cuda,P,ok
keep=[]
def load(loader,shard,device):
    result={}
    total=0
    for k,s in loader._sources.items():
        if not k.startswith(('vision.','aligner.','image_')):continue
        if len(s.shape)!=2 or not k.endswith('.weight'):
            result[k]=loader.load_tensor(k)
            continue
        t=loader.load_tensor(k,temporary=True)
        assert t.dtype==torch.bfloat16 and t.is_contiguous()
        pinned=torch.empty(t.shape,dtype=t.dtype,pin_memory=True)
        pinned.copy_(t)
        ptr=P()
        ok(cuda.cuMemHostGetDevicePointer_v2(C.byref(ptr),P(pinned.data_ptr()),0))
        storage=torch._C._construct_storage_from_data_pointer(ptr.value,torch.device(device),t.nbytes)
        v=torch.empty(0,dtype=t.dtype,device=device).set_(storage,0,tuple(t.shape))
        v._ada_vision_peer=True
        if not torch.equal(t,v.clone()):raise RuntimeError(k)
        keep.append(pinned)
        result[k]=v
        total+=t.nbytes
        del t
    assert len(keep)==131 and total==970088448
    print('VISION_PINNED',shard.rank,total,len(keep),len(result),flush=True)
    return result
