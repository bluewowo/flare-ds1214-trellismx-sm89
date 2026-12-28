#include <cstdint>
#include <cstring>
using U=uint32_t;
extern "C" int compact09(const U* old,const uint8_t* ex,int nex,int rows,U* packed,U* tail,int cap){
 int pos=0;
 for(int i=0;i<rows;i++,old+=9,packed+=5){
  U b=old[0]&255;int ptr=old[0]>>8;
  if(b<120||b>122||ptr>nex)return -1;
  U h=0xffffffffu, high[8]={};int n=0;bool wide=false;uint8_t vals[128];
  for(int j=0;j<4;j++){
   U lo=old[1+j]^(0u-(b&1)),mask=old[5+j];
   while(mask){
    int k=__builtin_ctz(mask);mask&=mask-1;
    if(ptr>=nex)return -2;
    U v=ex[ptr++];if(v<118||v>125)return -3;
    lo=(lo&~(1u<<k))|((v&1)<<k);vals[j*32+k]=v;
   }
   packed[j]=lo;
   U hi=old[j+5];
   if(b!=120)hi=0xffffffffu;
   while(hi){
    int k=__builtin_ctz(hi);hi&=hi-1;int x=j*32+k;
    U v=(old[5+j]&(1u<<k))?vals[x]:b+((old[j+1]>>k)&1);
    if(v==120||v==121)continue;
    if(v!=119&&v!=122)wide=true;
    high[x/16]|=(((v/2+64-60)&3u)<<(2*(x%16)));
    n++;h=(h<<8)|U(x);
   }
  }
  if(n>4||wide){
   if(pos+8>cap || pos>=0x1000000)return -4;
   if(wide){h=0xfd000000u|pos;memcpy(tail+pos,high,32);pos+=8;}
   else{
    h=0xfe000000u|pos;
    for(int j=0;j<4;j++){
     U a=0;
     for(int k=0;k<32;k++)a|=U(((high[2*j+k/16]>>(2*(k%16)))&3)!=0)<<k;
     tail[pos++]=a;
    }
   }
  }
  packed[4]=h;
 }
 return pos;
}
extern "C" int verify09(const U* old,const uint8_t* ex,int nex,int rows,const U* p,const U* tail,int cnt){
 int at=0;
 for(int i=0;i<rows;i++,old+=9,p+=5){
  if((old[0]>>8)!=U(at))return -1;
  U h=p[4],tag=h>>24,off=h&0xffffff;
  for(int x=0;x<128;x++){
   int j=x/32,k=x%32;
   int v=int(old[0]&255)+((old[1+j]>>k)&1);
   if(old[j+5]&(1u<<k)){if(at>=nex)return -2;v=ex[at++];}
   int low=(p[j]>>k)&1,r=120+low;
   if(tag==253){
    if(off+7>=U(cnt))return -3;
    int z=(tail[off+x/16]>>(2*(x%16)))&3;
    r+=z==3?-2:2*z;
   }else{
    bool hit=false;
    if(tag==254){if(off+3>=U(cnt))return -4;hit=(tail[off+j]>>k)&1;}
    else for(int t=0;t<4;t++)hit|=((h>>(8*t))&255)==U(x);
    if(hit)r=low?119:122;
   }
   if(v!=r)return -5;
  }
 }
 return (at==nex||(at==0&&nex==1))?0:-6;
}
