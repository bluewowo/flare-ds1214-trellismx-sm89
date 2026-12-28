constexpr int UF=UNROLL_COUNT;
__device__ __forceinline__ int cta24(){
 if(SWZ>0 && (SWZ==3 || ((SWZ==2)==(gridDim.x==320))))return (blockIdx.x>>1)+(blockIdx.y&1)*(gridDim.x>>1);
 return blockIdx.x;
 return blockIdx.x/4;
}
__device__ __forceinline__ int tile24(){
 if(SWZ>0 && (SWZ==3 || ((SWZ==2)==(gridDim.x==320))))return (blockIdx.y&~1u)+(blockIdx.x&1);
 return blockIdx.y;
 return blockIdx.y*4+(blockIdx.x&3);
}
#include "pair26.cuh"

__device__ __forceinline__ U bfpack(float x,float y){
 return __byte_perm(__float_as_uint(x),__float_as_uint(y),0x7632);
}
__device__ __forceinline__ unsigned short fp18pair(U s,U t){
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U r=((t*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U a=__byte_perm(q,r,0x5410),b=__byte_perm(q,r,0x7632);
 U m;
 asm("add.rn.f16x2 %0, %1, %2;":"=r"(m):"r"(a),"r"(b));
 asm("add.rn.f16x2 %0, %1, %1;":"=r"(m):"r"(m));
 unsigned short v;
 asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(v):"r"(m));
 return v;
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
template<int C,bool D,int W,int NR,int FIX>
__device__ __forceinline__ void dotfast(int4 d,const U* __restrict__ data,const U* __restrict__ planes,
 const unsigned char* __restrict__ exc,const half* __restrict__ lut,const float* __restrict__ x,half* out,int top,const int* rows,float (*partial)[W][128]){
 const int r=blockIdx.y,b=cta24(),t=threadIdx.x,l=t&31,w=t>>5;
 int n=FIX?FIX:d.z,j=D?2:b/40,nb=D?b:b%40;
 int ktiles=D?n>>4:320;
 constexpr int span=C==0?16:C==1?20:C==2?24:32;
 constexpr int bits=C==0?2:C==1?5:C==2?3:4;
 int row=l>>2,col=(l&3)*2;
 int last=(l+1)*span;
 int i=(last-1)/32;
 int ih=i==0?span-1:i-1;
 int ilane=(ih*32)/span;
 if(LANE==5) ilane=(l-1-int(((l*span-1)>>5)==i))&31;
 if(LANE==6) ilane=(l-1-int((l*span%32)>0 && (l*span%32)+span<=32))&31;
 if(LANE==7) ilane=(C==0?(l+30)&30:C==3?(l+31)&31:ilane);
 const U* mat=data+d.x+(j*n*20+nb*ktiles)*span;
 int base=d.y+j*n*160+nb*ktiles*8+row;
 constexpr int R=NR/8;
 int rr0=max(rows[row],0);int offset=D?rr0:rr0/6; constexpr int valid=8;
 const U *base17=(const U*)x+offset*(D?320:2560)+col*2;
 float d0[R]={},d1[R]={},d2[R]={},d3[R]={};
 // Stage the first complete K32 and its activation. K is 512,640 or 5120.
 U cur[4];uint4 curB;
 if(PF19>=2){
  const U* a0=mat+(2*w)*span;
  cur[0]=a0[i];cur[1]=a0[ih];cur[2]=a0[span+i];cur[3]=a0[span+ih];
  curB=*reinterpret_cast<const uint4*>(base17+w*16);
 }
 #pragma unroll UF
 for(int k=w*2;k<ktiles;k+=W*2){
  U ready[4];uint4 readyB;
  if(PF19>=2){
   #pragma unroll
   for(int h=0;h<4;h++)ready[h]=cur[h];
   readyB=curB;
   int next=k+2*W;
   if(PF19==3)next=min(next,ktiles-2);
   if(PF19==3 || next<ktiles){
    const U* a1=mat+next*span;
    cur[0]=a1[i];cur[1]=a1[ih];cur[2]=a1[span+i];cur[3]=a1[span+ih];
    curB=*reinterpret_cast<const uint4*>(base17+(next/2)*16);
   }
  }
  int si=base+16*(k/2);
  float sa,sc;
#if SC17==2
  const U* pp=planes+5*(si>>7);
  U sh=pp[4], idx=si&127;
  U pl=(pp[idx>>5]>>(idx&31))&0x101u;
  if(sh==0xffffffffu){
   sa=__uint_as_float((120u+(pl&1))<<23);
   sc=__uint_as_float((120u+(pl>>8))<<23);
  }else if((sh>>24)<253 || (sh>>24)==255){
   U j=sh^(idx*0x01010101u),k2=j^0x08080808u;
   bool ha=((j-0x01010101u)&~j&0x80808080u)!=0,hb=((k2-0x01010101u)&~k2&0x80808080u)!=0;
   if(LANE==4){
    ha=__vcmpeq4(sh,idx*0x01010101u)!=0;
    hb=__vcmpeq4(sh,(idx^8)*0x01010101u)!=0;
   }
   unsigned aa=pl&1,bb=pl>>8;
   sa=__uint_as_float((ha?122u-aa*3:120u+aa)<<23);
   sc=__uint_as_float((hb?122u-bb*3:120u+bb)<<23);
  }else{
   sa=fetchScale(planes,exc,si);sc=fetchScale(planes,exc,si+8);
  }
#elif SC17==1
  U sh=planes[5*(si>>7)+4];int idx=si&127;
  U pl=planes[5*(si>>7)+(idx>>5)]>>(idx&31);
  if(sh==0xffffffffu){
   sa=__uint_as_float((120u+(pl&1))<<23);sc=__uint_as_float((120u+((pl>>8)&1))<<23);
  }else{
   sa=fetchScale(planes,exc,si);sc=fetchScale(planes,exc,si+8);
  }
#else
  sa=fetchScale(planes,exc,si);sc=fetchScale(planes,exc,si+8);
#endif

  uint4 bp[R];
  #pragma unroll
  for(int j0=0;j0<R;j0++){
   const U* ptr=base17+(k/2)*16;
   bp[j0]=PF19>=2?readyB:*reinterpret_cast<const uint4*>(ptr);
  }
  U a[4]={};
  #pragma unroll
  for(int hk=0;hk<2;hk++){
   const U* tile=mat+(k+hk)*span;
   U lo=PF19>=2?ready[2*hk]:tile[i],hi=PF19>=2?ready[2*hk+1]:tile[ih];
   if(PF19==1 && hk==0 && k+2*W<ktiles) {
    auto addr=tile+2*W*span+i;
    asm volatile("prefetch.global.L1 [%0];"::"l"(addr));
   }
   if(LANE>=5 || LANE==1 || (LANE==2 && C==3) || (LANE==3 && C!=3)){
    hi=__shfl_sync(~0u,lo,ilane);
   }
   U state=__funnelshift_r(lo,hi,(-last)&31);
   U extra=hi>>((-last)&31);
   #pragma unroll
   for(int z=0;z<8;z+=2){
    constexpr bool pair=C==1;
    int shift=(pair?3-z/2:7-z)*bits;
    U elem=(shift<=16 ? (state>>shift) : __funnelshift_r(state,extra,shift))&65535;
    U elem2=pair?((1664525u*elem+1013904223u)&65535):((shift-bits<=16?(state>>(shift-bits)):__funnelshift_r(state,extra,shift-bits))&65535);
    unsigned short p;
    if((LUT18==1||LUT18==3)&&C==1){
     p=reinterpret_cast<const unsigned short*>(lut)[65536+elem];
    }else if(LUT18==2||(LUT18==3&&C!=3)){
     const unsigned char* u=reinterpret_cast<const unsigned char*>(lut)+(C==3?65536:0);
     p=u[elem]|(U(u[elem2])<<8);
    }else if(C==3)p=fp18pair(elem,elem2);
    else{
     U o=raw14(elem,elem2);
     if(PRESCALE){
      U gain=((__float_as_uint(z<4?sa:sc)>>23)-107u)*0x04000400u;
      asm("mul.rn.f16x2 %0,%1,%2;":"=r"(o):"r"(o),"r"(gain));
     }
     asm("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;":"=h"(p):"r"(o));
    }
    a[hk*2+z/4]|=U(p)<<((z&2)*8);
   }
  }
  #pragma unroll
  for(int rj=0;rj<R;rj++){
   uint4 B=bp[rj];float v0,v1,v2,v3;
   asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};" :
     "=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(B.x),"r"(B.y),"f"(0.f));
   U e0=__shfl_sync(~0u,B.z,(l&3)*8),e1=__shfl_sync(~0u,B.z,(l&3)*8+4);
   if(PRESCALE&&C!=3){
    float r0=__uint_as_float(e0-(5u<<23)),r1=__uint_as_float(e1-(5u<<23));
    d0[rj]+=v0*r0; d1[rj]+=v1*r1; d2[rj]+=v2*r0; d3[rj]+=v3*r1;
   }else{
    #if XTRA==2 || XTRA==3
    U ea=__float_as_uint(sa)-(127u<<23),ec=__float_as_uint(sc)-(127u<<23);
    if(e0>(10u<<23)&&e1>(10u<<23)){
     d0[rj]+=v0*__uint_as_float(ea+e0);d1[rj]+=v1*__uint_as_float(ea+e1);d2[rj]+=v2*__uint_as_float(ec+e0);d3[rj]+=v3*__uint_as_float(ec+e1);
    }else
#endif
    {
    float r0=__uint_as_float(e0),r1=__uint_as_float(e1);
    d0[rj]+=v0*(sa*r0);d1[rj]+=v1*(sa*r1);d2[rj]+=v2*(sc*r0);d3[rj]+=v3*(sc*r1);}
   }
  }
 }
 #pragma unroll
 for(int rj=0;rj<R;rj++){
  int idx=(l>>2)+(l&3)*40;
  partial[rj][w][idx]=d0[rj];partial[rj][w][idx^16]=d1[rj];partial[rj][w][idx^8]=d2[rj];partial[rj][w][idx^24]=d3[rj];
 }
 __syncthreads();
 if((XTRA==4||XTRA==5) && rows[1]<0){
  if(t<16){
   float val=0;
   #pragma unroll
   for(int i=0;i<W;i++)val+=partial[0][i][t];
   out[rows[0]*(D?5120:1280)+b*16+t]=half(val);
  }
  return;
 }
 if(W==2 && FASTEND && rows[1]<0){
  if(t<16){
   float val=partial[0][0][t]+partial[0][1][t];
   out[rows[0]*(D?5120:1280)+b*16+t]=half(val);
  }
  return;
 }
 for(int u=t;u<16*valid;u+=W*32){
  int h=u/16, rr=rows[h];
  if(rr>=0){
   int y=u%16,idx=(u&127)^((u&96)>>2);
   float val=0;
   #pragma unroll
   for(int i=0;i<W;i++)val+=partial[u/128][i][idx];
   out[rr*(D?5120:1280)+b*16+y]=half(val);
  }
 }
}
template<bool D,int W> __device__ __forceinline__ void byrate(MARGS,const int* groups){
 __shared__ float partial[ROWS/8][W][128];
 const int* rows=groups+tile24()*12;
 int b=cta24(),t=threadIdx.x,r=rows[0];
 if(r<0)return;
 int4 d=*reinterpret_cast<const int4*>(rows+8);
 if(!D && d.z && (b%40)*16>=d.z)return;
 if(!d.z||(!D && (b%40)*16>=d.z)){
  for(int u=t;u<16*ROWS;u+=blockDim.x)if(rows[u/16]>=0)out[rows[u/16]*(D?5120:1280)+16*b+u%16]=half(0.f);
  return;
 }
 #define G24(C,H) dotfast<C,D,W,8,H>(d,data,planes,exc,lut,x,out,top,rows,partial)
 #define APPLY(C) {if constexpr((FIX24==1 && D) || (FIX24==2 && !D) || FIX24==3) { if(d.z==640) G24(C,640);else G24(C,512); } else G24(C,0);}
 switch(d.w){case 0:APPLY(0);break;case 1:APPLY(1);break;case 2:APPLY(2);break;default:APPLY(3);}
}
extern "C" __global__ void aq_gate(MARGS,const int* groups){byrate<false,GW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
extern "C" __global__ void aq_down(MARGS,const int* groups){byrate<true,DW>(ids,meta,data,planes,exc,lut,x,out,top,groups);}
