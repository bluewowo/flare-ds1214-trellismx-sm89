#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U=unsigned;
using B=__nv_bfloat16;
template<int N>
__device__ __forceinline__ float had(float x,float* sm){
 int t=threadIdx.x;
 #pragma unroll
 for(int i=1;i<N;i*=2){
  float y;
  if(i<32)y=__shfl_xor_sync(~0u,x,i);
  else{sm[t]=x;__syncthreads();y=sm[t^i];__syncthreads();}
  x=(t&i)?y-x:x+y;
 }
 return __fdiv_rn(x,sqrtf(float(N)));
}
__device__ __forceinline__ void pack18(float x,U* out){
 float a=fabsf(x);
 #pragma unroll
 for(int i=16;i;i>>=1)a=fmaxf(a,__shfl_xor_sync(~0u,a,i));
 const U v=__float_as_uint(__fdiv_rn(a,448.f));
 int e=a==0?0:min(127,max(-127,int(v>>23)-127+int(bool(v&0x7fffff))));

 int l=threadIdx.x&31;
#if PACK==1
 float v2=(e<127 && e>-127)?x*__uint_as_float(U(127-e)<<23):ldexpf(x,-e);
 U raw=(U)__nv_fp8_e4m3(v2).__x;
#elif PACK==2
 // Same power of two even at both ends. No implicit FTZ.
 float v2=x*__uint_as_float(U(127-e/2)<<23)*__uint_as_float(U(127-(e-e/2))<<23);
 U raw=(U)__nv_fp8_e4m3(v2).__x;
#else
 U raw=(U)__nv_fp8_e4m3(ldexpf(x,-e)).__x;
#endif
 U lo=raw|(__shfl_xor_sync(~0u,raw,1)<<8);
 U vv=lo|(__shfl_xor_sync(~0u,lo,8)<<16);
 U v1=__shfl_xor_sync(~0u,vv,16);
 if(l<8&&!(l&1))((uint4*)out)[l/2]=make_uint4(vv,v1,U(e+127)<<23,0);

}
extern "C" __global__ void aq_input(const B* src,const half* suh,float* out,const int* ids,int* groups,int N,const int4* meta){
 // One independent CTA groups routed rows; no cross-block dependency.
 if(blockIdx.x==gridDim.x-1){
  __shared__ int cnt[385],off[385],live;
  int t=threadIdx.x;
  if(t<385)cnt[t]=0;
  if(!t)live=0;
  for(int j=t;j<N*12;j+=512)groups[j]=-1;
  __syncthreads();
  int id=t<N?ids[t]:384,e=(unsigned)id<384?id:384;
  int ord=t<N?atomicAdd(cnt+e,1):0;
  __syncthreads();
  #if ORDER
  __shared__ int high;
  if(!t)high=0;
  int4 m=t<384&&cnt[t]?meta[t]:make_int4(0,0,0,0);
  bool front=ORDER==1?m.z==640:ORDER==2?m.w!=3:ORDER==3?(m.z==640&&m.w!=3):(m.z==512);
  int n=t<385?(cnt[t]+7)/8:0;
  __syncthreads();
  if(n)off[t]=atomicAdd(front?&live:&high,n);
  __syncthreads();
  if(n&&!front)off[t]+=live;
#else
  if(t<385&&cnt[t])off[t]=atomicAdd(&live,(cnt[t]+7)/8);
#endif
  __syncthreads();
  if(t<N){
    int tile=off[e]+(ord>>3);
    groups[12*tile+(ord&7)]=t;
    if(!(ord&7))reinterpret_cast<int4*>(groups+12*tile+8)[0]=e<384?meta[e]:make_int4(0,0,0,0);
  }
  return;
 }
 __shared__ float s[512];
 int i=blockIdx.x*512+threadIdx.x;
 float x=had<512>(float(half(float(src[i]))),s)*float(suh[i%5120]);
 pack18(had<128>(x,s),(U*)out+(i/32)*16);
}
#include "scale09.cuh"
#define MARGS const int* ids,const int4* meta,const U* data,const U* planes,const unsigned char* exc,const half* lut,const float* x,half* out,int top
#include "v26.cuh"
extern "C" __global__ void aq_mid(const int* ids,const int4* meta,const half* mid,const half* sign,const half* in,float* out){
 int r=blockIdx.y,e=ids[r],t=threadIdx.x,b=blockIdx.x;
 if(e<0 || e>=384 || meta[e].z<=128*b)return;
 int idx=(t/64)*32+(t%32)+b*128+((t/32)%2)*640;
 __shared__ float s[256];
#if NEWMID
 float f=float(in[r*1280+idx]);
 f=had<128>(f,s)*float(mid[e*1920+idx]);
 f=had<128>(f,s);
 float y=__shfl_xor_sync(~0u,f,1);
 if((t&1)==0){
  f=fminf(f,10.f);s[t/2]=f/(1.f+expf(-f))*fminf(10.f,fmaxf(-10.f,y));
 }
 __syncthreads();
 // Warp 4..7 retire permanently. Remaining threads rendezvous on a named 128-thread barrier.
 if(t>=128)return;
 float z=s[t];
 asm volatile("bar.sync 1, 128;":::"memory");
 #pragma unroll
 for(int pass=0;pass<2;pass++){
  #pragma unroll
  for(int i=1;i<128;i*=2){
   float y;
   if(i<32)y=__shfl_xor_sync(~0u,z,i);
   else{s[t]=z;asm volatile("bar.sync 1, 128;":::"memory");y=s[t^i];asm volatile("bar.sync 1, 128;":::"memory");}
   z=(t&i)?y-z:z+y;
  }
  z=__fdiv_rn(z,sqrtf(128.f));
  if(!pass)z*=float(mid[e*1920+1280+b*128+t]);
 }
 pack18(z,(U*)out+r*320+(b*4+t/32)*16);
#else
 float f=float(in[r*1280+idx]);
 f=had<128>(f,s)*float(mid[e*1920+idx]);
 f=had<128>(f,s)*float(sign[e*1920+b*256+t]);
 float y=__shfl_xor_sync(~0u,f,1);
 if((t&1)==0){
  f=fminf(f,10.f);s[t/2]=f/(1.f+expf(-f))*fminf(10.f,fmaxf(-10.f,y));
 }
 __syncthreads();
 if(t<128){
  float a=s[t]*float(sign[e*1920+1280+b*128+t]);
  __syncwarp();
  // All block threads must participate in the block-wide transform below.
  s[t+128]=a;
 }
 __syncthreads();
 float z=s[128+(t&127)];
 __syncthreads();
 z=had<128>(z,s)*float(mid[e*1920+1280+b*128+(t&127)]);

 z=had<128>(z,s);
 if(t<128){
  pack18(z,(U*)out+r*320+(b*4+t/32)*16);
 }
#endif
}
extern "C" __global__ void aq_sum(const half* y,const float* weight,const half* svh,B* out,int top){
 int token=blockIdx.y,t=threadIdx.x,h=blockIdx.x*512+t;
 __shared__ float s[512];
 float total=0;
#if POST==1 || POST==2
 // A warp owns an entire 128-channel transform. Stage six results in original route order.
 __shared__ float tile[6][512];
 int l=t&31, w=t>>5;
 #pragma unroll
 for(int k=w;k<24;k+=16){
   int j=k/4, base=k%4*128+l;
   float a[4];
   #pragma unroll
   for(int m=0;m<4;++m)a[m]=float(y[(token*6+j)*5120+blockIdx.x*512+base+m*32]);
   #pragma unroll
   for(int i=1;i<32;i*=2){
    #pragma unroll
    for(int m=0;m<4;m++){
     float u=__shfl_xor_sync(~0u,a[m],i);a[m]=(l&i)?u-a[m]:a[m]+u;
    }
   }
   float g=a[0]+a[1],d=a[0]-a[1],e=a[2]+a[3],q=a[2]-a[3];
   a[0]=g+e;a[1]=d+q;a[2]=g-e;a[3]=d-q;
   #pragma unroll
   for(int m=0;m<4;m++)tile[j][base+m*32]=__fdiv_rn(a[m],sqrtf(128.f));
 }
 __syncthreads();
 #pragma unroll
 for(int j=0;j<6;j++)total+=tile[j][t]*float(svh[h])*weight[token*6+j];
#elif POST==3
 // Fold inter-warp stages for all six rows into just two shared transfers.
 __shared__ float tile[6][512];
 float a[6];
 #pragma unroll
 for(int j=0;j<6;j++){
  float x=float(y[(token*6+j)*5120+h]);
  #pragma unroll
  for(int i=1;i<32;i*=2){float z=__shfl_xor_sync(~0u,x,i);x=(t&i)?z-x:x+z;}
  tile[j][t]=a[j]=x;
 }
 __syncthreads();
 #pragma unroll
 for(int j=0;j<6;j++){
  float z=tile[j][t^32];a[j]=(t&32)?z-a[j]:a[j]+z;
 }
 __syncthreads();
 #pragma unroll
 for(int j=0;j<6;j++)tile[j][t]=a[j];
 __syncthreads();
 #pragma unroll
 for(int j=0;j<6;j++){
  float z=tile[j][t^64];float v=(t&64)?z-a[j]:a[j]+z;
  total+=__fdiv_rn(v,sqrtf(128.f))*float(svh[h])*weight[token*6+j];
 }
#else
 for(int j=0;j<top;j++){
  int i=token*top+j;
  float z=had<128>(float(y[i*5120+h]),s);
  total+=z*float(svh[h])*weight[i];
 }
#endif
 out[token*5120+h]=B(had<512>(total,s));
}
