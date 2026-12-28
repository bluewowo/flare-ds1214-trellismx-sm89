// Reproduce the upstream procedural NPK grid, with no FP4 instruction requirement.
// State projections use half-add then E2M1 (ties to smaller magnitude) or native E4M3.
template<bool E4> __device__ __forceinline__ float project(U s) {
 U q=((s*0xCBAC1FEDu)&0x8FFF8FFFu)^0x3B603B60u;
 half h=__hadd(__ushort_as_half(q),__ushort_as_half(q>>16));
 if(E4)return float(__nv_fp8_e4m3(__hadd(h,h)));
 float v=float(h);
 float a=fabsf(v)*__uint_as_float(0x3fb33332u);
 float bias=a<2.f?4194304.f:8388608.f;
 float z=__fadd_rn(a,bias)-bias;
 z=a>5.f?6.f:fminf(z,4.f);
 return copysignf(z,v);
}
extern "C" __global__ void aq_verify(half* out){
 U i=blockIdx.x*blockDim.x+threadIdx.x;
 out[i]=half(project<false>(i));out[i+65536]=half(project<true>(i));
}
