constexpr int UF=UNROLL_COUNT;
#include "pair14.cuh"
#include "grouped.cuh"
__device__ __forceinline__ U bfpack(float x,float y){
 return __byte_perm(__float_as_uint(x),__float_as_uint(y),0x7632);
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
 const unsigned char* __restrict__ exc,const half* __restrict__ lut,const float* __restrict__ x,half* out,int top,const int* rows,float (*partial)[W][128]){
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
 constexpr int R=ROWS/8;
 const U* input[R];
 float d0[R]={},d1[R]={},d2[R]={},d3[R]={};
 #pragma unroll
 for(int rj=0;rj<R;rj++){
  int route=rows[row+rj*8];
  input[rj]=(const U*)(x+(route<0?0:(D?route*320:(route/top)*2560))+col/2);
 }
 #pragma unroll UF
 for(int k=w;k<ktiles;k+=W){
  const U* tile=mat+k*span;
  U lo=tile[i],hi=tile[ih];
  U state=__funnelshift_r(lo,hi,(-last)&31);
  U extra=hi>>((-last)&31);
  int si=base+16*(k/2);
  float sa=fetchScale(planes,exc,si),sc=fetchScale(planes,exc,si+8);
  U a[4];
  #pragma unroll
  for(int z=0;z<8;z+=2){
   constexpr bool pair=C==1;
   int shift=(pair?3-z/2:7-z)*bits;
   U elem=__funnelshift_r(state,extra,shift)&65535;
   U elem2=pair?((1664525u*elem+1013904223u)&65535):(__funnelshift_r(state,extra,shift-bits)&65535);
   float scale=z<4?sa:sc;
   if(C==3){
     float2 p=fpair14(elem,elem2);
     a[z/2]=bfpack(p.x*scale,p.y*scale);
   }else{
     U o=raw14(elem,elem2);
     #if FAST14
     // E2M1 values are zero or normal half, scales are powers of two.
     U sign=o&0x80008000u, mag=o&0x7fff7fffu;
     U nonzero;
     asm("set.ne.u32.f16x2 %0,%1,%2;":"=r"(nonzero):"r"(mag),"r"(0u));
     U bias=((__float_as_uint(scale)>>23)-15u)*0x00800080u;
     a[z/2]=sign|((((mag>>3)&0x0fff0fffu)+bias)&nonzero);
     #else
     a[z/2]=bfpack(float(__ushort_as_half(o))*scale,float(__ushort_as_half(o>>16))*scale);
     #endif
   }
  }
  U a0=a[0],a1=a[2],a2=a[1],a3=a[3];
  #pragma unroll
  for(int rj=0;rj<R;rj++){
  const U* p=input[rj]+k*8;
  U b0=p[0],b1=p[4];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" :
     "+f"(d0[rj]),"+f"(d1[rj]),"+f"(d2[rj]),"+f"(d3[rj]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
 }
 }

 #pragma unroll
 for(int rj=0;rj<R;rj++){
  partial[rj][w][l]=d0[rj];partial[rj][w][32+l]=d1[rj];partial[rj][w][64+l]=d2[rj];partial[rj][w][96+l]=d3[rj];
 }
 __syncthreads();
 for(int u=t;u<128*R;u+=W*32){
  int h=u/16, rr=rows[h];
  if(rr>=0){
   int y=u%16,idx=(y&7)*4+(h%8)/2+(h%2)*32+(y/8)*64;
   float val=0;
   #pragma unroll
   for(int i=0;i<W;i++)val+=partial[u/128][i][idx];
   out[rr*(D?5120:1280)+b*16+y]=half(val);
  }
 }
}
template<bool D,int W> __device__ __forceinline__ void byrate(MARGS,const int* groups){
 __shared__ float partial[ROWS/8][W][128];
 const int* rows=groups+blockIdx.y*ROWS;
 int b=blockIdx.x,t=threadIdx.x,r=rows[0];
 if(r<0)return;
 int e=ids[r];
 int4 d=(e>=0&&e<384)?meta[e]:make_int4(0,0,0,0);
 if(!d.z||(!D && (b%40)*16>=d.z)){
  for(int u=t;u<16*ROWS;u+=blockDim.x)if(rows[u/16]>=0)out[rows[u/16]*(D?5120:1280)+16*b+u%16]=half(0.f);
  return;
 }
 #define APPLY(C) dotfast<C,D,W>(d,data,planes,exc,lut,x,out,top,rows,partial)
 switch(d.w){case 0:APPLY(0);break;case 1:APPLY(1);break;case 2:APPLY(2);break;default:APPLY(3);}
}
extern "C" __global__ void aq_gate(MARGS,const int* groups){byrate<false,GW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
extern "C" __global__ void aq_down(MARGS,const int* groups){byrate<true,DW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
