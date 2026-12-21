// One output channel per thread, with individual input-group scales and zero points.
// Paired discrete Gauss-Seidel: minimize the full quadratic over all 3 x 3 code pairs.
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void update_pairs(const float* __restrict__ H,const float* __restrict__ V,
    const float* __restrict__ S,const uint8_t* __restrict__ Z,uint8_t* Q,
    float* delta,int n,int k){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=n)return;
    float v[32];
    #pragma unroll
    for(int j=0;j<32;j++)v[j]=(j<k?V[j*n+col]:0.f);
    for(int i=0;i<k;i+=2){
        float r=0.f,u=0.f;
        #pragma unroll
        for(int j=0;j<32;j++){
            r=(j==i?v[j]:r);
            u=(j==i+1?v[j]:u);
        }
        float a=H[32*i+i],b=H[32*(i+1)+i+1],c=H[32*i+i+1];
        int x=i*n+col,y=x+n;
        int z=Q[x],w=i+1<k?Q[y]:0;
        float sx=S[x],sy=i+1<k?S[y]:0.f;
        int bx=z,by=w;
        float best=0.f;
        #pragma unroll
        for(int nx=0;nx<3;nx++){
          float dx=(nx-z)*sx;
          #pragma unroll
          for(int ny=0;ny<3;ny++){
            float dy=(ny-w)*sy;
            float score=dx*(a*dx-2*r)+dy*(dy*b-2*u+2*c*dx);
            if(score<best){best=score;bx=nx;by=ny;}
          }
        }
        Q[x]=bx;
        if(i+1<k)Q[y]=by;
        float dx=(bx-z)*sx,dy=(by-w)*sy;
        delta[x]=dx;
        if(i+1<k)delta[y]=dy;
        #pragma unroll
        for(int j=0;j<32;j++)v[j]-=dx*H[32*i+j]+dy*H[32*(i+1)+j];
    }
}
__global__ void init_plane(const float* __restrict__ T,const float* __restrict__ W,
    const float* __restrict__ S,const uint8_t* __restrict__ Z,uint8_t* Q,
    float* delta,int n,int k){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=n)return;
    float v[32];
    #pragma unroll
    for(int j=0;j<32;j++)v[j]=(j<k?W[j*n+col]:0.f);
    for(int i=0;i<k;i++){
        float a=0;
        #pragma unroll
        for(int j=0;j<32;j++)a=(i==j?v[j]:a);
        int x=i*n+col;
        int code=max(0,min(2,__float2int_rn(a/S[x])+int(Z[x])));
        Q[x]=code;
        float dx=(code-int(Z[x]))*S[x]-a;
        delta[x]=dx;
        #pragma unroll
        for(int j=0;j<32;j++)v[j]+=dx*T[32*i+j];
    }
}
extern "C" void tile(int plane,const float*H,const float*V,const float*S,const uint8_t*Z,
                      uint8_t*Q,float*D,int n,int k,cudaStream_t stream){
    if(plane)init_plane<<<(n+63)/64,64,0,stream>>>(H,V,S,Z,Q,D,n,k);
    else update_pairs<<<(n+63)/64,64,0,stream>>>(H,V,S,Z,Q,D,n,k);
}
