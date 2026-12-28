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

__device__ __forceinline__ float2 project2(U s,U t){
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U r=((t*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 U a=__byte_perm(q,r,0x5410),b=__byte_perm(q,r,0x7632);
 U m;asm("add.rn.f16x2 %0, %1, %2;":"=r"(m):"r"(a),"r"(b));
 U z=m&0x7fff7fffu;
 U plus;
 asm("set.eq.u32.f16x2 %0, %1, %2;":"=r"(plus):"r"(z&0x03ff03ffu),"r"(0x03250325u));
 z+=plus&0x00010001u;
 U w;
 asm("fma.rn.f16x2 %0, %1, %2, %3;":"=r"(w):"r"(z),"r"(0x3d993d99u),"r"(0x63fc63fcu));
 asm("sub.rn.f16x2 %0, %1, %2;":"=r"(w):"r"(w),"r"(0x63fc63fcu));
 U small;asm("min.f16x2 %0, %1, %2;":"=r"(small):"r"(w),"r"(0x44004400u));
 U big;asm("set.ge.u32.f16x2 %0, %1, %2;":"=r"(big):"r"(z),"r"(0x43254325u));
 U o=(big&0x46004600u)|(~big&small)|(m&0x80008000u);
 return make_float2(float(__ushort_as_half((unsigned short)o)),float(__ushort_as_half(o>>16)));
}
extern "C" __global__ void aq_verify(half* out){
 U i=blockIdx.x*blockDim.x+threadIdx.x;
 float2 p=project2(i,65535-i);out[i]=half(p.x);out[i+65536]=half(p.y);
}
