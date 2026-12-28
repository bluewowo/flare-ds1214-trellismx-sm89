__device__ __forceinline__ float exact12(const half* s,int u){
 const int n=128*46080;
 auto codes=reinterpret_cast<const unsigned char*>(s+128*224);
 unsigned a=codes[u];
 if(a<224)return float(s[(u/46080)*224+a]);
 auto offsets=reinterpret_cast<const unsigned*>(codes+n);
 auto literals=reinterpret_cast<const half*>(offsets+n/32);
 return float(literals[offsets[u/32]+a-224]);
}
