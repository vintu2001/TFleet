#include "tensorfleet/kernels.h"

#include "tensorfleet/cuda_check.h"

namespace tensorfleet {
namespace {

__global__ void layernorm_kernel(const float* input, const float* gamma, const float* beta,
                                 float* output, int cols, float eps) {
    const int row = blockIdx.x;
    const float* x = input + row * cols;
    float* y = output + row * cols;

    extern __shared__ float sdata[];
    float* smean = sdata;
    float* svar = sdata + blockDim.x;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum += x[i];
    }
    smean[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smean[threadIdx.x] += smean[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float mean = smean[0] / static_cast<float>(cols);

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = x[i] - mean;
        var_sum += d * d;
    }
    svar[threadIdx.x] = var_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            svar[threadIdx.x] += svar[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float inv_std = rsqrtf(svar[0] / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float norm = (x[i] - mean) * inv_std;
        y[i] = norm * gamma[i] + beta[i];
    }
}

}  // namespace

void launch_layernorm(const float* input, const float* gamma, const float* beta, float* output,
                      int rows, int cols, float eps, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const size_t shmem = sizeof(float) * kThreads * 2;
    layernorm_kernel<<<rows, kThreads, shmem, stream>>>(input, gamma, beta, output, cols, eps);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
