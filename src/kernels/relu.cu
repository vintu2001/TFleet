#include "tensorfleet/kernels.h"

#include "tensorfleet/cuda_check.h"

namespace tensorfleet {
namespace {

__global__ void relu_kernel(const float* input, float* output, int n) {
    const int idx4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 >= n) {
        return;
    }

    if (idx4 + 3 < n) {
        const float4 v = reinterpret_cast<const float4*>(input)[idx4 / 4];
        float4 out;
        out.x = fmaxf(v.x, 0.0f);
        out.y = fmaxf(v.y, 0.0f);
        out.z = fmaxf(v.z, 0.0f);
        out.w = fmaxf(v.w, 0.0f);
        reinterpret_cast<float4*>(output)[idx4 / 4] = out;
        return;
    }

    for (int i = idx4; i < n; ++i) {
        output[i] = fmaxf(input[i], 0.0f);
    }
}

}  // namespace

void launch_relu(const float* input, float* output, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int blocks = ((n + 3) / 4 + kThreads - 1) / kThreads;
    relu_kernel<<<blocks, kThreads, 0, stream>>>(input, output, n);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
