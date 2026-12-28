// Reproduce the upstream procedural NPK grid, with no FP4 instruction requirement.
// State projections use half-add then E2M1 (ties to smaller magnitude) or native E4M3.
template<bool E4> __device__ __forceinline__ float project(U s) {
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 half h=__hadd(__ushort_as_half(q),__ushort_as_half(q>>16));
 if(E4)return float(__nv_fp8_e4m3(__hadd(h,h)));
 float v=float(h);
 float a=fabsf(v);
 float z=__fmaf_rn(a,__uint_as_float(0x3fb33332u),8388606.f)-8388606.f;
 z=a>3.57142857f?6.f:fminf(z,4.f);
 return copysignf(z,v);
}

__device__ __forceinline__ U raw14(U s,U t){
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U r=((t*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U a=__byte_perm(q,r,0x5410),b=__byte_perm(q,r,0x7632);
 U m;asm("add.rn.f16x2 %0, %1, %2;":"=r"(m):"r"(a),"r"(b));
 U z=m&0x7fff7fffu;
 U w,small,big;
 U g=0x3d993d99u+((m>>2)&0x00010001u);
 asm("fma.rn.f16x2 %0, %1, %2, %3;":"=r"(w):"r"(z),"r"(g),"r"(0x63fc63fcu));
#if STYLE==1
 asm("min.f16x2 %0, %1, %2;":"=r"(small):"r"(w),"r"(0x64026402u));
#if XTRA==1 || XTRA==3 || XTRA==5
 asm("fma.rn.sat.f16x2 %0, %1, %2, %3;":"=r"(big):"r"(z),"r"(0x60006000u),"r"(0xe724e724u));
#else
 asm("set.ge.f16x2.f16x2 %0, %1, %2;":"=r"(big):"r"(z),"r"(0x43254325u));
#endif
 U bias,o;
 asm("fma.rn.f16x2 %0, %1, %2, %3;":"=r"(bias):"r"(big),"r"(0x40004000u),"r"(0xe3fce3fcu));
 asm("add.rn.f16x2 %0, %1, %2;":"=r"(o):"r"(small),"r"(bias));
 o |= (m&0x80008000u);
#elif STYLE==2
 asm("min.f16x2 %0, %1, %2;":"=r"(small):"r"(w),"r"(0x64026402u));
 asm("set.ge.u32.f16x2 %0, %1, %2;":"=r"(big):"r"(z),"r"(0x43254325u));
 U tmp=small^(big&0x00060006u),o;
 asm("sub.rn.f16x2 %0, %1, %2;":"=r"(o):"r"(tmp),"r"(0x63fc63fcu));
 o|=m&0x80008000u;
#else
 asm("min.f16x2 %0, %1, %2;":"=r"(small):"r"(w),"r"(0x64026402u));
 // For abs(x) >= 3.572, subtract 1020 instead of 1022 after clamping.
 asm("set.ge.u32.f16x2 %0, %1, %2;":"=r"(big):"r"(z),"r"(0x43254325u));
 U bias=0x63fc63fcu^(big&0x00040004u),o;
 asm("sub.rn.f16x2 %0, %1, %2;":"=r"(o):"r"(small),"r"(bias));
 o|=m&0x80008000u;
#endif
 return o;
}

__device__ __forceinline__ float2 fpair14(U s,U t){
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U r=((t*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U a=__byte_perm(q,r,0x5410),b=__byte_perm(q,r,0x7632);
 U m;
 asm("add.rn.f16x2 %0, %1, %2;":"=r"(m):"r"(a),"r"(b));
 asm("add.rn.f16x2 %0, %1, %1;":"=r"(m):"r"(m));
 unsigned short v;
 asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(v):"r"(m));
 asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(m):"h"(v));
 return make_float2(float(__ushort_as_half(m)),float(__ushort_as_half(m>>16)));
}
extern "C" __global__ void aq_verify(half* out){
 U i=blockIdx.x*blockDim.x+threadIdx.x;
 U m=raw14(i,65535-i);
 float2 v=fpair14(i,65535-i);
 out[i]=__ushort_as_half(m);out[i+65536]=half(v.x);
 out[i+131072]=__ushort_as_half(m>>16);out[i+196608]=half(v.y);
}
