#include <cstdint>
#include <cmath>
#include <cstring>
extern "C" int compress(const uint8_t* raw,const uint8_t* scale,int rows,int cols,uint32_t* bits,_Float16* a,int b){
 const float lut[]={0,.5f,1,1.5f,2,3,4,6};
 int bad=0;
 #pragma omp parallel for reduction(+:bad) num_threads(8)
 for(int i=0;i<rows*cols/64;++i){
  float v[64],avg=0;uint32_t mask[2]={},big[2]={};
  for(int j=0;j<64;j++){
   unsigned char x=raw[32*i+j/2]>>(4*(j%2));
   unsigned u=unsigned(scale[2*i+j/32])<<23;float s;memcpy(&s,&u,4);
   v[j]=lut[x&7]*s;avg+=v[j];mask[j/32]|=unsigned((x>>3)&1)<<(j%32);
  }
  float m=avg/64;
  if(b==2){
   m*=.6f;
   for(int t=0;t<6;t++){
    float sum=0,den=0;
    for(float x:v){float r=x>2*m?3:1;sum+=x*r;den+=r*r;}
    m=sum/den;
   }
   for(int j=0;j<64;j++)big[j/32]|=unsigned(v[j]>2*m)<<(j%32);
  }
  a[i]=m;
  if(!std::isfinite(float(a[i])))bad++;
  for(int k=0;k<2;k++){bits[i*2*b+k]=mask[k];if(b==2)bits[i*4+2+k]=big[k];}
 }
 return bad;
}
