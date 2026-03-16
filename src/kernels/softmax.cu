#include "tensorfleet/kernels.h"

#include <cfloat>

#include "tensorfleet/cuda_check.h"

namespace tensorfleet {
namespace {

__global__ void softmax_kernel(const float* input, float* output, int cols) {
    const int row = blockIdx.x;
    const float* in = input + row * cols;
    float* out = output + row * cols;

    extern __shared__ float smem[];
    float* smax = smem;
    float* ssum = smem + blockDim.x;

    float max_val = -FLT_MAX;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        max_val = fmaxf(max_val, in[i]);
    }
    smax[threadIdx.x] = max_val;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    max_val = smax[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = expf(in[i] - max_val);
        out[i] = v;
        sum += v;
    }
    ssum[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float inv = 1.0f / ssum[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out[i] *= inv;
    }
}

}  // namespace

void launch_softmax(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const size_t shmem = sizeof(float) * kThreads * 2;
    softmax_kernel<<<rows, kThreads, shmem, stream>>>(input, output, cols);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
