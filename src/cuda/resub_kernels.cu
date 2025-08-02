#include "cuda_utils.cuh"
#include <stdlib.h>

#define word_width 32
#define THREADS_PER_PROBLEM 32  // Number of threads working on each problem

// CUDA kernel version of solve_resub_overlap_t using flattened array
__device__ int solve_resub_overlap_cuda(int i, int j, int k, int l, word *flat_problem, int size, int nWords, int problem_offset) 
{
    uint32_t res = ((1U << i) | (1U << j) | (1U << k) | (1U << l)); 
    word qs[32] = {0};
    int n_divs = 30;
    
    for (int h = 0; h * word_width < size; h++) {
        // Access flattened array: flat_problem[problem_offset + row_id * nWords + word_id]
        word t_i = flat_problem[problem_offset + i * nWords + h];
        word t_j = flat_problem[problem_offset + j * nWords + h];
        word t_k = flat_problem[problem_offset + k * nWords + h];
        word t_l = flat_problem[problem_offset + l * nWords + h];
        word t_off = flat_problem[problem_offset + n_divs * nWords + h];
        word t_on = flat_problem[problem_offset + (n_divs + 1) * nWords + h];

        qs[0]  |=  (t_off &  t_i &  t_j) & ( t_k &  t_l);
        qs[1]  |=  (t_on  &  t_i &  t_j) & ( t_k &  t_l);
        qs[2]  |=  (t_off & ~t_i &  t_j) & ( t_k &  t_l);
        qs[3]  |=  (t_on  & ~t_i &  t_j) & ( t_k &  t_l);
        qs[4]  |=  (t_off &  t_i & ~t_j) & ( t_k &  t_l);
        qs[5]  |=  (t_on  &  t_i & ~t_j) & ( t_k &  t_l);
        qs[6]  |=  (t_off & ~t_i & ~t_j) & ( t_k &  t_l);
        qs[7]  |=  (t_on  & ~t_i & ~t_j) & ( t_k &  t_l);
        qs[8]  |=  (t_off &  t_i &  t_j) & (~t_k &  t_l);
        qs[9]  |=  (t_on  &  t_i &  t_j) & (~t_k &  t_l);
        qs[10] |=  (t_off & ~t_i &  t_j) & (~t_k &  t_l);
        qs[11] |=  (t_on  & ~t_i &  t_j) & (~t_k &  t_l);
        qs[12] |=  (t_off &  t_i & ~t_j) & (~t_k &  t_l);
        qs[13] |=  (t_on  &  t_i & ~t_j) & (~t_k &  t_l);
        qs[14] |=  (t_off & ~t_i & ~t_j) & (~t_k &  t_l);
        qs[15] |=  (t_on  & ~t_i & ~t_j) & (~t_k &  t_l);
        qs[16] |=  (t_off &  t_i &  t_j) & ( t_k & ~t_l);
        qs[17] |=  (t_on  &  t_i &  t_j) & ( t_k & ~t_l);
        qs[18] |=  (t_off & ~t_i &  t_j) & ( t_k & ~t_l);
        qs[19] |=  (t_on  & ~t_i &  t_j) & ( t_k & ~t_l);
        qs[20] |=  (t_off &  t_i & ~t_j) & ( t_k & ~t_l);
        qs[21] |=  (t_on  &  t_i & ~t_j) & ( t_k & ~t_l);
        qs[22] |=  (t_off & ~t_i & ~t_j) & ( t_k & ~t_l);
        qs[23] |=  (t_on  & ~t_i & ~t_j) & ( t_k & ~t_l);
        qs[24] |=  (t_off &  t_i &  t_j) & (~t_k & ~t_l);
        qs[25] |=  (t_on  &  t_i &  t_j) & (~t_k & ~t_l);
        qs[26] |=  (t_off & ~t_i &  t_j) & (~t_k & ~t_l);
        qs[27] |=  (t_on  & ~t_i &  t_j) & (~t_k & ~t_l);
        qs[28] |=  (t_off &  t_i & ~t_j) & (~t_k & ~t_l);
        qs[29] |=  (t_on  &  t_i & ~t_j) & (~t_k & ~t_l);
        qs[30] |=  (t_off & ~t_i & ~t_j) & (~t_k & ~t_l);
        qs[31] |=  (t_on  & ~t_i & ~t_j) & (~t_k & ~t_l);
    }
    
    for (int h = 0; h < 16; h++) {
        int fail = ((qs[2*h] != 0) && (qs[2*h+1] != 0));
        res = fail ? 0 : res; // resub fails
    }
    return res;
}

// CUDA kernel: Thread I handles i=I%THREADS_PER_PROBLEM for problem I/THREADS_PER_PROBLEM
// Multiple threads collaboratively solve each problem
__global__ void solve_resub_problems_kernel(word *flat_problems, uint32_t *solutions, int M, int N, int K, int D) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int problem_id = global_tid / THREADS_PER_PROBLEM;
    int thread_in_problem = global_tid % THREADS_PER_PROBLEM;
    
    if (problem_id >= M) return;
    
    int size = 1 << N;
    int nWords = size / word_width + (size % word_width != 0 ? 1 : 0);
    int problem_offset = problem_id * (D + 2) * nWords;
    
    uint32_t local_res = 0;
    
    // Each thread handles multiple values of i using stride pattern
    for (int i = thread_in_problem; i < 30; i += THREADS_PER_PROBLEM) {
        for (int j = i + 1; j < 30; j++) {
            for (int k = j + 1; k < 30; k++) {
                for (int l = k + 1; l < 30; l++) {
                    uint32_t temp = solve_resub_overlap_cuda(i, j, k, l, flat_problems, size, nWords, problem_offset);
                    local_res = local_res ? local_res : temp;
                }
            }
        }
    }
    
    // Reduction within threads working on same problem
    __shared__ uint32_t shared_results[256]; // Assuming blockDim.x <= 256
    int shared_idx = threadIdx.x;
    shared_results[shared_idx] = local_res;
    __syncthreads();
    
    // First thread of each problem group performs reduction
    if (thread_in_problem == 0) {
        uint32_t final_res = 0;
        for (int t = 0; t < THREADS_PER_PROBLEM && (problem_id * THREADS_PER_PROBLEM + t) < global_tid + THREADS_PER_PROBLEM; t++) {
            int idx = (threadIdx.x / THREADS_PER_PROBLEM) * THREADS_PER_PROBLEM + t;
            if (idx < blockDim.x) {
                final_res = final_res ? final_res : shared_results[idx];
            }
        }
        solutions[problem_id] = final_res;
    }
}

// Host function to launch CUDA kernel - takes pre-flattened array
void solve_resub_problems_cuda(word *flat_problems, uint32_t *solutions, int M, int N, int K, int D) {
    int size = 1 << N;
    int nWords = size / word_width + (size % word_width != 0 ? 1 : 0);
    int total_elements = M * (D + 2) * nWords;
    
    // Allocate device memory
    word *d_flat_problems;
    uint32_t *d_solutions;
    
    CHECK_CUDA_ERROR(cudaMalloc(&d_flat_problems, total_elements * sizeof(word)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_solutions, M * sizeof(uint32_t)));
    
    // Copy data to device
    CHECK_CUDA_ERROR(cudaMemcpy(d_flat_problems, flat_problems, total_elements * sizeof(word), cudaMemcpyHostToDevice));
    
    // Launch kernel - adjust for multiple threads per problem
    int blockSize = 256;
    int totalThreads = M * THREADS_PER_PROBLEM;
    int numBlocks = (totalThreads + blockSize - 1) / blockSize;
    
    solve_resub_problems_kernel<<<numBlocks, blockSize>>>(d_flat_problems, d_solutions, M, N, K, D);
    CHECK_CUDA_ERROR(cudaGetLastError());
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    // Copy results back
    CHECK_CUDA_ERROR(cudaMemcpy(solutions, d_solutions, M * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    
    // Cleanup
    CHECK_CUDA_ERROR(cudaFree(d_flat_problems));
    CHECK_CUDA_ERROR(cudaFree(d_solutions));
}