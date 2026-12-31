#include "r4d_attn_gen.hip"
// q,k,v,o: rows x (heads*128). mode 0: bf16; 1: i8 scores; 2: i8 scores + fp8 values
extern "C" int race(const void*q,const void*k,const void*k8,const float*ks,const void*v,const float*vs,void*o,
                    const int*cu,const int*ck,int nq,int nh,void*s){
  const int w=nh*128;
  return r4d_attn_ps(q,k,k8,ks,v,o,cu,nullptr,nullptr,0,nullptr,1,nq,nh,nh,128,0.08838834764831845f,0,w,w,w,nh,w,w,(hipStream_t)s,vs,ck);
}
