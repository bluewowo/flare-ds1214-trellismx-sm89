extern "C" __global__ void aq_groups(const int* ids,int* map,int N){
 __shared__ int count[385],off[385],base[385],live,order[6144];
 const int t=threadIdx.x;
 int *groups=map+N;
 int nt=(N+385*(ROWS-1))/ROWS;
 if(t<385)count[t]=0;
 if(t==0)live=0;
 for(int i=t;i<nt*(ROWS+2);i+=blockDim.x)groups[i]=-1;
 __syncthreads();
 for(int i=t;i<N;i+=blockDim.x){
  int id=ids[i];int e=(unsigned)id<384?id:384;
  order[i]=atomicAdd(count+e,1);
 }
 __syncthreads();
 if(t<385&&count[t]){
  int total=count[t],q=(total+ROWS-1)/ROWS;
  int start=atomicAdd(&live,(total<<16)+q);
  off[t]=start&65535; base[t]=start>>16;
 }
 __syncthreads();
 for(int i=t;i<N;i+=blockDim.x){
  int id=ids[i];int e=(unsigned)id<384?id:384;
  int g=off[e]+order[i]/ROWS,j=order[i]%ROWS;
  map[i]=g*ROWS+j;int* a=groups+g*(ROWS+2);a[j]=i;
  if(!j){a[ROWS]=base[e]+order[i];a[ROWS+1]=min(ROWS,count[e]-order[i]);}
 }
}
extern "C" __global__ void aq_sort(const uint2* in,uint2* out,const int* map,int N){
 const int* rows=map+N+blockIdx.y*(ROWS+2);
 int offset=rows[ROWS],n=rows[ROWS+1];
 if(n<=0)return;
 int tile=blockIdx.x*4;
 for(int u=threadIdx.x;u<n*32;u+=blockDim.x){
  int h=u/32,l=u%32,r=rows[h]/6;
  out[(offset*160+(tile+l/8)*n+h)*8+(l&7)]=in[r*1280+tile*8+l];
 }
}
