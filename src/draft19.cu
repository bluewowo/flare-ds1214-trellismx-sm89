#include <cuda_bf16.h>
#include <cuda_fp16.h>
using B=__nv_bfloat16;
using U=unsigned;
#include "scc12.cuh"

// Load one contiguous strip of 32 groups instead of reloading each scalar for 32 lanes.
template<int N,bool Dual>
__device__ __forceinline__ float2 duo(const U* w1,const half* s1,const U* w3,const half* s3,const B* x,int row){
 int l=threadIdx.x&31;float a=0,b=0;
 constexpr int K=N/64;
 #pragma unroll
 for(int base=0;base<K;base+=32){
  int u=row*K+base+((base+l<K)?l:0);
  uint2 w= ((const uint2*)w1)[u],v={0,0};
  float q=exact12(s1,u),r=0;
  if(Dual){v=((const uint2*)w3)[u];r=exact12(s3,u);}
  constexpr int u19=DU;
  #pragma unroll u19
  for(int j=0;j<min(32,K-base);j++){
   float x0=float(x[(base+j)*64+l]),x1=float(x[(base+j)*64+l+32]);
   U bit0=__shfl_sync(~0u,w.x,j),bit1=__shfl_sync(~0u,w.y,j);
   float m0=__uint_as_float(__float_as_uint(x0)^((bit0<<(31-l))&0x80000000u));
   float m1=__uint_as_float(__float_as_uint(x1)^((bit1<<(31-l))&0x80000000u));
   a=fmaf(m0+m1,__shfl_sync(~0u,q,j),a);
   if(Dual){
    U p0=__shfl_sync(~0u,v.x,j),p1=__shfl_sync(~0u,v.y,j);
    float n0=__uint_as_float(__float_as_uint(x0)^((p0<<(31-l))&0x80000000u));
    float n1=__uint_as_float(__float_as_uint(x1)^((p1<<(31-l))&0x80000000u));
    b=fmaf(n0+n1,__shfl_sync(~0u,r,j),b);
   }
  }
 }
 #pragma unroll
 for(int i=16;i>0;i/=2){
  a+=__shfl_down_sync(~0u,a,i);if(Dual)b+=__shfl_down_sync(~0u,b,i);
 }
 return make_float2(a,b);
}
extern "C" __global__ void up(const U* w1,const half* s1,const U* w3,const half* s3,const int* ids,const B* x,B* h){
 int tid=blockIdx.x*NW+threadIdx.x/32,t=blockIdx.y,e=ids[t];
 float v=0;
 if(e>=0&&e<128){
  int m=e*576+tid;
  float2 ab=duo<5120,true>(w1,s1,w3,s3,x+(t/3)*5120,m);
  float a=fminf(10.f,ab.x),b=fminf(10.f,fmaxf(-10.f,ab.y));
  v=a/(1.f+expf(-a))*b;
 }
 if(threadIdx.x%32==0)h[t*576+tid]=__float2bfloat16(v);
}
extern "C" __global__ void down(const U* w,const half* s,const int* ids,const float* weights,const B* h,B* y){
 int tid=blockIdx.x*NW+threadIdx.x/32,t=blockIdx.y;
 float v=0;
 for(int k=t*3;k<t*3+3;k++){
  int e=ids[k];
  if(e>=0&&e<128)v+=weights[k]*duo<576,false>(w,s,nullptr,nullptr,h+576*k,e*5120+tid).x;
 }
 if(threadIdx.x%32==0)y[t*5120+tid]=__float2bfloat16(v);
}
