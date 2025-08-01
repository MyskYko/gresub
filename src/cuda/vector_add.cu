#include "cuda_utils.cuh"

__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

void vectorAdd(const float* a, const float* b, float* c, int n) {
    const int blockSize = 256;
    const int numBlocks = (n + blockSize - 1) / blockSize;
    
    vectorAddKernel<<<numBlocks, blockSize>>>(a, b, c, n);
    CHECK_CUDA_ERROR(cudaGetLastError());
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}