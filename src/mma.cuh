#include "procedural.cuh"
#include "grouped.cuh"
__device__ __forceinline__ U bfpack(float x,float y){
 return __bfloat16_as_ushort(__float2bfloat16(x))|(U(__bfloat16_as_ushort(__float2bfloat16(y)))<<16);
}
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
 const unsigned char* __restrict__ exc,const half* __restrict__ lut,const float* __restrict__ x,half* out,int top,const int* rows){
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
 int route=rows[row];
 const float* input=x+(route<0?0:(D?route*640:(route/top)*5120))+col;
 float d0=0,d1=0,d2=0,d3=0;
 #pragma unroll 2
 for(int k=w;k<ktiles;k+=W){
  const U* tile=mat+k*span;
  U lo=tile[i],hi=tile[ih];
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
  U a0=bfpack(v[0]*sa,v[1]*sa),a1=bfpack(v[4]*sc,v[5]*sc);
  U a2=bfpack(v[2]*sa,v[3]*sa),a3=bfpack(v[6]*sc,v[7]*sc);
  const float* p=input+k*16;
  U b0=bfpack(p[0],p[1]),b1=bfpack(p[8],p[9]);
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" :
     "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
 }
 __shared__ float partial[W][128];
 partial[w][l]=d0;partial[w][32+l]=d1;partial[w][64+l]=d2;partial[w][96+l]=d3;
 __syncthreads();
 for (int u=t;u<128;u+=W*32){
  int h=u/16, rr=rows[h];
  if(rr>=0){
   int y=u%16,idx=(y&7)*4+h/2+(h%2)*32+(y/8)*64;
   float val=0;
   #pragma unroll
   for(int i=0;i<W;i++)val+=partial[i][idx];
   out[rr*(D?5120:1280)+b*16+y]=half(val);
  }
 }
}
template<bool D,int W> __device__ __forceinline__ void byrate(MARGS,const int* groups){
 const int* rows=groups+blockIdx.y*ROWS;
 int b=blockIdx.x,t=threadIdx.x,r=rows[0];
 if(r<0)return;
 int e=ids[r];
 int4 d=(e>=0&&e<384)?meta[e]:make_int4(0,0,0,0);
 if(!d.z||(!D && (b%40)*16>=d.z)){
  if(t<16*ROWS && rows[t/16]>=0)out[rows[t/16]*(D?5120:1280)+16*b+(t%16)]=half(0.f);
  return;
 }
 #define APPLY(C) dotfast<C,D,W>(d,data,planes,exc,lut,x,out,top,rows)
 switch(d.w){case 0:APPLY(0);break;case 1:APPLY(1);break;case 2:APPLY(2);break;default:APPLY(3);}
}
extern "C" __global__ void aq_gate(MARGS,const int* groups){byrate<false,GW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
extern "C" __global__ void aq_down(MARGS,const int* groups){byrate<true,DW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
