"""Shape-limited MXFP8 TC-GEMV overrides for the private SM89 worker."""
def install():
    import functools,os
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as gemv
    original=gemv.compile_mxfp8_tc_gemv
    if hasattr(original,'_ada08'):return
    @functools.wraps(original)
    def tuned(ordinal,n,in_features,padded_k,max_rows,split_k,warps,n_per_cta=16,**kw):
        if int(max_rows)<=4 and int(n_per_cta)==16 and int(split_k)>0:
            key=(n,in_features,split_k,warps)
            if padded_k==in_features and key in ((5120,576,1,4),(4096,1280,1,8)):
                kw['cache_hint']='cs'
                n_per_cta=8
            elif key==(1152,5120,4,8) and padded_k==5120 and max_rows in (3,4):
                kw['cache_hint']='cs'
                kw['w11a']=False
            # Only split-K=1. Other shapes rely on precomputed flag space.
            if key in ((8192,1280,1,8),(5120,2048,1,8),(25600,1536,1,4)) and padded_k==in_features:
                n_per_cta=8
                kw['w11a']=True
                kw['cache_hint']='evict' if n==25600 else 'cs'
            if int(ordinal)==0:
                print('GEMV_PLAN',n,in_features,padded_k,max_rows,split_k,warps,n_per_cta,kw,flush=True)
        return original(ordinal,n,in_features,padded_k,max_rows,split_k,warps,n_per_cta,**kw)
    tuned._ada08=True
    gemv.compile_mxfp8_tc_gemv=tuned
