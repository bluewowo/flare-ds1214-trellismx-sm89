// Pack rows of a given expert into small lists; no device-host count transfer.
// One block for up to 6144 route IDs. Padded routes go to expert bucket 384.
#ifndef ROWS
#define ROWS 4
#endif
extern "C" __global__ void aq_groups(const int* ids,int* groups,int N){
 __shared__ int count[385],off[385],live,order[6144];
 const int t=threadIdx.x;
 if(t<385) count[t]=0;
 if(t==0)live=0;
 for(int i=t;i<N*ROWS;i+=blockDim.x)groups[i]=-1;
 __syncthreads();
 for(int i=t;i<N;i+=blockDim.x){
  int id=ids[i];int e=(unsigned)id<384?id:384;
  order[i]=atomicAdd(count+e,1);
 }
 __syncthreads();
 if(t<385&&count[t])off[t]=atomicAdd(&live,(count[t]+ROWS-1)/ROWS);
 __syncthreads();
 for(int i=t;i<N;i+=blockDim.x){
  int id=ids[i];int e=(unsigned)id<384?id:384;
  groups[off[e]*ROWS+order[i]]=i;
 }
}
