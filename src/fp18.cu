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
 U raw=(U)__nv_fp8_e4m3(ldexpf(x,-e)).__x;
 U lo=raw|(__shfl_xor_sync(~0u,raw,1)<<8);
 U vv=lo|(__shfl_xor_sync(~0u,lo,8)<<16);
 U v1=__shfl_xor_sync(~0u,vv,16);
 if(l<8&&!(l&1))((uint4*)out)[l/2]=make_uint4(vv,v1,U(e+127)<<23,0);

}
extern "C" __global__ void aq_input(const B* src,const half* suh,float* out){
 __shared__ float s[512];
 int i=blockIdx.x*512+threadIdx.x;
 float x=had<512>(float(half(float(src[i]))),s)*float(suh[i%5120]);
 pack18(had<128>(x,s),(U*)out+(i/32)*16);
}
#include "scale09.cuh"
__device__ __forceinline__ float decode(const U* tile,int code,int nw,int j,const half* lut){
 int bits=code==1?5:code==0?2:code==2?3:4;
 int end=((code==1?j/2:j)+1)*bits;
 int i=(end-1)/32;
 U lo=tile[i],hi=tile[i==0?nw-1:i-1];
 U state=__funnelshift_r(lo,hi,(-end)&31)&65535u;
 if(code==1 && (j&1))state=(1664525u*state+1013904223u)&65535u;
 return float(lut[(code==3?65536:0)+state]);
}
template<bool DOWN>
__device__ void matrix(const int* ids,const int4* meta,const U* data,const U* planes,const unsigned char* exc,
                       const half* lut,const float* x,half* out,int top){
 int r=blockIdx.y,e=ids[r],b=blockIdx.x,t=threadIdx.x,l=t&31,w=t>>5;
 int4 d=(e>=0&&e<384)?meta[e]:make_int4(0,0,0,0);
 int n=d.z,code=d.w;
 int j=DOWN?2:b/40, nb=DOWN?b:b%40;
 int width=DOWN?n:5120, ktiles=width/16;
 if(!n || (!DOWN && nb*16>=n)){
  if(t<16)out[r*(DOWN?5120:1280)+16*b+t]=half(0.f);
  return;
 }
 int nw=code==0?16:code==1?20:code==2?24:32;
 int row=l>>2, col=(l&3)*2;
 const U* mat=data+d.x+(j*n*20+nb*ktiles)*nw;
 int base=d.y+j*n*160+nb*ktiles*8;
 const float* input=x+(DOWN?r*640:(r/top)*5120);
 float a=0.f,c=0.f;
 for(int k=w;k<ktiles;k+=8){
  const U* tile=mat+k*nw;
  float va=0,vc=0;
  #pragma unroll
  for(int z=0;z<4;z++){
   float f=input[k*16+col+(z&1)+(z>>1)*8];
   va=fmaf(f,decode(tile,code,nw,l*8+z,lut),va);
   vc=fmaf(f,decode(tile,code,nw,l*8+z+4,lut),vc);
  }
  int si=base+16*(k/2)+row;
  a=fmaf(va,fetchScale(planes,exc,si),a);
  c=fmaf(vc,fetchScale(planes,exc,si+8),c);
 }
 #pragma unroll
 for(int i=2;i>0;i>>=1){a+=__shfl_xor_sync(~0u,a,i);c+=__shfl_xor_sync(~0u,c,i);}
 __shared__ float partial[8][16];
 if(!(l&3)){partial[w][row]=a;partial[w][row+8]=c;}
 __syncthreads();
 if(t<16){
  float v=0;
  #pragma unroll
  for(int i=0;i<8;i++)v+=partial[i][t];
  out[r*(DOWN?5120:1280)+b*16+t]=half(v);
 }
}
#define MARGS const int* ids,const int4* meta,const U* data,const U* planes,const unsigned char* exc,const half* lut,const float* x,half* out,int top
#include "fp18.cuh"
extern "C" __global__ void aq_mid(const int* ids,const int4* meta,const half* mid,const half* sign,const half* in,float* out,const int* groups){
 int r=blockIdx.y,e=ids[r],t=threadIdx.x,b=blockIdx.x;
 if(e<0 || e>=384 || meta[e].z<=128*b)return;
 int idx=(t/64)*32+(t%32)+b*128+((t/32)%2)*640;
 __shared__ float s[256];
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
  int map=groups[blockIdx.y];int idx17=map/ROWS,loc=map%ROWS;
  const int* g=groups+gridDim.y+idx17*(ROWS+2);
  pack18(z,(U*)out+g[ROWS]*320+((b*4+t/32)*g[ROWS+1]+loc)*16);
 }
}
extern "C" __global__ void aq_sum(const half* y,const float* weight,const half* svh,B* out,int top){
 int token=blockIdx.y,t=threadIdx.x,h=blockIdx.x*512+t;
 __shared__ float s[512];
 float total=0;
 for(int j=0;j<top;j++){
  int i=token*top+j;
  float z=had<128>(float(y[i*5120+h]),s);
  total+=z*float(svh[h])*weight[i];
 }
 out[token*5120+h]=B(had<512>(total,s));
}
