__device__ __forceinline__ float fetchScale(const U* __restrict__ planes,const unsigned char* exc,int k){
 const U *p=planes+5*(k>>7); U h=p[4],i=k&127,low=(p[i>>5]>>(i&31))&1u;int val=120+low;
 U tag=h>>24; const U* ext=reinterpret_cast<const U*>(exc);
 if(tag==253u){U q=(ext[(h&0xffffff)+(i>>4)]>>((i&15)*2))&3;val+=q==3?-2:int(q*2);}
 else {bool hit;
  if(tag==254u) hit=(ext[(h&0xffffff)+(i>>5)]>>(i&31))&1u;
  else {U v=h^(i*0x01010101u);hit=((v-0x01010101u)&~v&0x80808080u)!=0;}
  if(hit)val=low?119:122;}
 return __uint_as_float(unsigned(val)<<23);
}
