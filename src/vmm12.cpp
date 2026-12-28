#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <unistd.h>
#define TRY(e) do{CUresult r=(e); if (r!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(r,&s);fprintf(stderr,"vmm12 %d %s %s\n",__LINE__,#e,s?s:"?"); return int(r);}}while(0)
static constexpr size_t PART=16<<20;
extern "C" int make12(int* fd){
 CUdevice dev;TRY(cuCtxGetDevice(&dev));
 CUmemAllocationProp prop={};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
 prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=dev;
 prop.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
 size_t g;TRY(cuMemGetAllocationGranularity(&g,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));if(PART%g)return -1;
 CUmemGenericAllocationHandle h;TRY(cuMemCreate(&h,PART,&prop,0));
 TRY(cuMemExportToShareableHandle(fd,h,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,0));
 TRY(cuMemRelease(h));return 0;
}
extern "C" int share12(int* fds,CUdeviceptr* out){
 CUdevice dev;TRY(cuCtxGetDevice(&dev));
 CUdeviceptr ptr;TRY(cuMemAddressReserve(&ptr,4*PART,0,0,0));
 CUmemAccessDesc a={};a.location.type=CU_MEM_LOCATION_TYPE_DEVICE;a.location.id=dev;a.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
 for (int j=0;j<4;j++){
  CUmemGenericAllocationHandle h;TRY(cuMemImportFromShareableHandle(&h,(void*)(uintptr_t)fds[j],CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
  TRY(cuMemMap(ptr+j*PART,PART,0,h,0));TRY(cuMemRelease(h));
  TRY(cuMemSetAccess(ptr+j*PART,PART,&a,1));
 }
 *out=ptr;return 0;
}
