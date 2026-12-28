#include <cstdint>
#include <algorithm>
// Per 128 scale bytes: first word = base + 24-bit offset, then 4 delta and 4 exception masks.
// No approximation. Offsets address the concatenated exceptions of ONE layer, one rank.
extern "C" int encode(const uint8_t* x, int n, uint32_t *out,uint8_t *exc) {
 if(n%128) return -1;
 int nz=0;
 for(int i=0;i<n;i+=128,x+=128,out+=9) {
  int hist[256]={},b=0,best=0;
  for(int j=0;j<128;j++) hist[x[j]]++;
  for(int j=0;j<255;j++) if(hist[j]+hist[j+1]>best){b=j;best=hist[j]+hist[j+1];}
  if(nz>=16777216)return -2;
  out[0]=(nz<<8)|b;
  for(int w=0;w<4;w++){
   uint32_t d=0,m=0;
   for(int j=0;j<32;j++){
    int v=x[32*w+j];
    d|=uint32_t(v==b+1)<<j;
    if(v!=b && v!=b+1){m|=1u<<j;exc[nz++]=v;}
   }
   out[1+w]=d;out[5+w]=m;
  }
 }
 return nz;
}
extern "C" int verify(const uint8_t* x, int n, const uint32_t *out,const uint8_t *exc){
 for(int i=0;i<n;i+=128,x+=128,out+=9){
  int p=out[0]>>8,b=out[0]&255;
  for(int j=0;j<128;j++){
   int v=((out[5+j/32]>>(j%32))&1)?exc[p++]:b+((out[1+j/32]>>(j%32))&1);
   if(v!=x[j])return -1;
  }
 }
 return 0;
}
