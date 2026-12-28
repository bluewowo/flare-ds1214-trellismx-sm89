// Exact BF16 lookup. One block owns one row. Payload followed by row offsets and exceptions.
extern "C" __global__ void fetch10(const unsigned char* base,const void* idx,const int* live,unsigned short* out,int wide,int stride){
 const int n=129280, j=blockIdx.x, lane=threadIdx.x;
 long long r=wide?((const long long*)idx)[j]:((const int*)idx)[j];
 out+=j*stride;
 if ((live&&j>=*live)||r<0||r>=n){
  for(int k=lane;k<1280;k+=256)out[k]=0;
  return;
 }
 const unsigned char* row=base+r*1920;
 #pragma unroll
 for(int k=lane;k<1280;k+=256){
  unsigned low=row[k], e=(row[1280+k/2]>>((k&1)*4))&15;
  out[k]=(low&127)|((low&128)<<8)|((e+112)<<7);
 }
 __syncthreads();
 const unsigned* offsets=(const unsigned*)(base+n*1920);
 for(unsigned i=offsets[r]+lane;i<offsets[r+1];i+=256){
  unsigned v=offsets[n+1+i];out[v>>16]=v&65535;
 }
}
