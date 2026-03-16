#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tensorfleet {

void launch_gemm(const float* a, const float* b, float* c, int m, int n, int k,
                 cudaStream_t stream = 0);
void launch_gemm_fp16(const half* a, const half* b, float* c, int m, int n, int k,
                      cudaStream_t stream = 0);
void launch_add_bias(float* output, const float* bias, int rows, int cols,
                     cudaStream_t stream = 0);
void launch_relu(const float* input, float* output, int n, cudaStream_t stream = 0);
void launch_softmax(const float* input, float* output, int rows, int cols,
                    cudaStream_t stream = 0);
void launch_layernorm(const float* input, const float* gamma, const float* beta,
                      float* output, int rows, int cols, float eps,
                      cudaStream_t stream = 0);

}  // namespace tensorfleet
