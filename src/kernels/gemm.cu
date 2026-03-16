#include "tensorfleet/kernels.h"

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/nvtx_helpers.h"

namespace tensorfleet {
namespace {

template <int Tile>
__global__ void gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int m, int n, int k) {
    __shared__ float as[Tile][Tile + 1];
    __shared__ float bs[Tile][Tile + 1];

    const int row = blockIdx.y * Tile + threadIdx.y;
    const int col = blockIdx.x * Tile + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (k + Tile - 1) / Tile; ++t) {
        const int a_col = t * Tile + threadIdx.x;
        const int b_row = t * Tile + threadIdx.y;

        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            acc += as[threadIdx.y][i] * bs[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

}  // namespace

void launch_gemm(const float* a, const float* b, float* c, int m, int n, int k, cudaStream_t stream) {
    TF_NVTX_RANGE("GEMM_FP32");
    constexpr int kTile = 32;
    const dim3 block(kTile, kTile);
    const dim3 grid((n + kTile - 1) / kTile, (m + kTile - 1) / kTile);
    gemm_kernel<kTile><<<grid, block, 0, stream>>>(a, b, c, m, n, k);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
