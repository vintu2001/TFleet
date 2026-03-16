#include "tensorfleet/kernels.h"

#include "tensorfleet/cuda_check.h"

namespace tensorfleet {
namespace {

__global__ void add_bias_kernel(float* output, const float* bias, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (idx >= total) {
        return;
    }

    const int col = idx % cols;
    output[idx] += bias[col];
}

}  // namespace

void launch_add_bias(float* output, const float* bias, int rows, int cols, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int total = rows * cols;
    const int blocks = (total + kThreads - 1) / kThreads;
    add_bias_kernel<<<blocks, kThreads, 0, stream>>>(output, bias, rows, cols);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
