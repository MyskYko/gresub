#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>
#include <iostream>
#include <stdint.h>

#define CHECK_CUDA_ERROR(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                      << " code=" << error << " \"" << cudaGetErrorString(error) << "\"" << std::endl; \
            exit(1); \
        } \
    } while(0)

#define word uint32_t

void vectorAdd(const float* a, const float* b, float* c, int n);
void solve_resub_problems_cuda(word *flat_problems, uint32_t *solutions, int M, int N, int K, int D);

#endif // CUDA_UTILS_CUH