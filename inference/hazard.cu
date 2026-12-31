// Exact integration for every trial q at a fixed prefix. The matrix never spans pairs of receivers.
// One warp shares the four-answer prefix data and coalesces 32 receiver coefficients.
#include <cuda_runtime.h>
#include <cmath>
__global__ void trial(double *out,const double *h,const double *d,const double *cov,
                      const double *weight,int b,int v,int p,int n,int m){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=blockIdx.y*blockDim.y+threadIdx.y; // last row is an empty trial (no q)
    int bs=blockIdx.z; // record, orientation, subset
    int row=bs/p;
    if (i>=n || j>48) return;
    double sum=0.0;
    for(int u=0;u<v;++u) {
        const double *h0=h+(size_t(row)*v+u)*m*n;
        const double *d0=d+(size_t(row)*v+u)*n;
        const double *x0=cov+(size_t(bs)*v+u)*m;
        double val=d0[i]+(j==48 ? 0.0:d0[j]);
        #pragma unroll 4
        for (int r=0;r<m;r++) {
            double a=h0[r*n+i];
            double z=(j==48 ? a:fmax(a,h0[r*n+j]));
            val+=fmax(0.0,z-x0[r]);
        }
        sum+=weight[bs*v+u]*exp(-val);
    }
    out[(size_t(bs)*49+j)*n+i]=sum;
}
extern "C" int extend(double *out,const double *h,const double *d,const double *cov,
                      const double *weight,int b,int v,int p,int n,int m,cudaStream_t st) {
    trial<<<dim3((n+63)/64,(49+3)/4,b*2*p),dim3(64,4),0,st>>>(out,h,d,cov,weight,b,v,p,n,m);
    return int(cudaGetLastError());
}
