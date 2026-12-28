constexpr int UF=UNROLL_COUNT;
__device__ __forceinline__ U stream_word(const U* ptr) {
 U w;
#if STREAM == 1
 unsigned long long policy;
 asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
 asm("ld.global.L2::cache_hint.u32 %0,[%1],%2;" : "=r"(w): "l"(ptr),"l"(policy));
 return w;
#elif STREAM == 2
 return __ldcs(ptr);
#else
 return *ptr;
#endif
}
#include "optproc.cuh"
#ifndef GW
#define GW 8
#endif
#ifndef DW
#define DW 2
#endif
#ifndef BYTECODE
#define BYTECODE 1
#endif
template<int C,bool D,int W>
__device__ __forceinline__ void dotfast(int4 d,const U* __restrict__ data,const U* __restrict__ planes,
 const unsigned char* __restrict__ exc,const half* __restrict__ lut,const float* __restrict__ x,half* out,int top){
 const int r=blockIdx.y,b=blockIdx.x,t=threadIdx.x,l=t&31,w=t>>5;
 int n=d.z,j=D?2:b/40,nb=D?b:b%40;
 int ktiles=D?n>>4:320;
 constexpr int span=C==0?16:C==1?20:C==2?24:32;
 constexpr int bits=C==0?2:C==1?5:C==2?3:4;
 int row=l>>2,col=(l&3)*2;
 int last=(l+1)*span;
 int i=(last-1)/32;
 int ih=i==0?span-1:i-1;
 const U* mat=data+d.x+(j*n*20+nb*ktiles)*span;
 int base=d.y+j*n*160+nb*ktiles*8+row;
 const float* input=x+(D?r*640:(r/top)*5120)+col;
 float a=0.f,c=0.f;
 #pragma unroll UF
 for(int k=w;k<ktiles;k+=W){
  const U* tile=mat+k*span;
  U lo=stream_word(tile+i),hi=stream_word(tile+ih);
  U state=__funnelshift_r(lo,hi,(-last)&31);
  U extra=hi>>((-last)&31);
  int si=base+16*(k/2);
  float sa=fetchScale(planes,exc,si),sc=fetchScale(planes,exc,si+8);
  float v[8];
  #pragma unroll
  for(int z=0;z<8;z++){
   constexpr bool pair=C==1;
   int shift=(pair?3-z/2:7-z)*bits;
   U elem=__funnelshift_r(state,extra,shift)&65535;
   if(pair && (z&1))elem=(1664525u*elem+1013904223u)&65535;
   if(BYTECODE==2)v[z]=project<C==3>(elem);
   else if(C==3)v[z]=float(lut[65536+elem]);
   else if(BYTECODE)v[z]=float(((const signed char*)lut)[elem])*.5f;
   else v[z]=float(lut[elem]);
  }
  float va=0,vc=0;
  #pragma unroll
  for(int z=0;z<4;z++){
   float f=input[k*16+(z&1)+(z>>1)*8];
   va=fmaf(f,v[z],va);vc=fmaf(f,v[z+4],vc);
  }
  a=fmaf(va,sa,a);c=fmaf(vc,sc,c);
 }
 #pragma unroll
 for(int i=2;i>0;i>>=1){a+=__shfl_xor_sync(~0u,a,i);c+=__shfl_xor_sync(~0u,c,i);}
 __shared__ float partial[W][16];
 if(!(l&3)){partial[w][row]=a;partial[w][row+8]=c;}
 __syncthreads();
 if(t<16){
  float v=0;
  #pragma unroll
  for(int i=0;i<W;i++)v+=partial[i][t];
  out[r*(D?5120:1280)+b*16+t]=half(v);
 }
}
template<bool D,int W> __device__ __forceinline__ void byrate(MARGS){
 int r=blockIdx.y,b=blockIdx.x,t=threadIdx.x,e=ids[r];
 int4 d=(e>=0&&e<384)?meta[e]:make_int4(0,0,0,0);
 if(!d.z||(!D && (b%40)*16>=d.z)){
  if(t<16)out[r*(D?5120:1280)+16*b+t]=half(0.f);
  return;
 }
 #define APPLY(C) dotfast<C,D,W>(d,data,planes,exc,lut,x,out,top)
 switch(d.w){case 0:APPLY(0);break;case 1:APPLY(1);break;case 2:APPLY(2);break;default:APPLY(3);}
}
extern "C" __global__ void aq_gate(MARGS){byrate<false,GW>(ids,meta,data,planes,exc,lut,x,out,top);}
extern "C" __global__ void aq_down(MARGS){byrate<true,DW>(ids,meta,data,planes,exc,lut,x,out,top);}
