// One thread per output channel. H is the [32,32] covariance tile;
// Y is the preconditioned residual. Up to 32 codes.
#include <cuda_runtime.h>
#include <stdint.h>
template<int K, bool Init> __global__ void code_tile(
 const float* __restrict__ H,const float* __restrict__ Y,
 const float* __restrict__ S,const uint8_t* __restrict__ Z,
 uint8_t* Q,float* delta,int m) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=m) return;
    float r[32];
    #pragma unroll
    for (int t=0;t<32;t++) r[t]=Y[t*m+j];
    for(int i=0;i<32;i++){
        int k=i*m+j;
        float v=0;
        #pragma unroll
        for (int t=0;t<32;t++) if(t==i)v=r[t];
        float scale=S[k];
        int z=Z[k];
        float diag=H[32*i+i];
        int old=Init ? 0: Q[k];
        int code=Init ? __float2int_rn(v/scale)+z:__float2int_rn(v/(scale*diag))+old;
        code=max(0,min(K-1,code));
        Q[k]=code;
        float step=Init ? (code-z)*scale-v:(code-old)*scale;
        delta[k]=step;
        #pragma unroll
        for(int t=0;t<32;t++) r[t]+=(Init ? step:-step)*H[i*32+t];
    }
}
extern "C" void run(int levels,int init,const float* h,const float* y,const float* s,const uint8_t* z,uint8_t* q,float* d,int m,cudaStream_t stream){
#define LAUNCH(K) if(init)code_tile<K,true><<<(m+63)/64,64,0,stream>>>(h,y,s,z,q,d,m);else code_tile<K,false><<<(m+63)/64,64,0,stream>>>(h,y,s,z,q,d,m);
 if(levels==3){LAUNCH(3)}
 else if(levels==4){LAUNCH(4)}
 else if(levels==8){LAUNCH(8)}
 else if(levels==16){LAUNCH(16)}
 else if(levels==32){LAUNCH(32)}
}
