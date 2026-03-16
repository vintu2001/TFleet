#include "tensorfleet/kernels.h"

#include <mma.h>

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/nvtx_helpers.h"

namespace tensorfleet {
namespace {

using namespace nvcuda;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

__global__ void gemm_fp16_kernel(const half* a, const half* b, float* c, int m, int n, int k) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const int warps_per_row = (n + WMMA_N - 1) / WMMA_N;
    const int warp_m = warp_id / warps_per_row;
    const int warp_n = warp_id % warps_per_row;

    const int row = warp_m * WMMA_M;
    const int col = warp_n * WMMA_N;

    if (row >= m || col >= n) {
        return;
    }

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int kk = 0; kk < k; kk += WMMA_K) {
        if (kk + WMMA_K <= k) {
            wmma::load_matrix_sync(a_frag, a + row * k + kk, k);
            wmma::load_matrix_sync(b_frag, b + kk * n + col, n);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    wmma::store_matrix_sync(c + row * n + col, c_frag, n, wmma::mem_row_major);
}

}  // namespace

void launch_gemm_fp16(const half* a, const half* b, float* c, int m, int n, int k, cudaStream_t stream) {
    TF_NVTX_RANGE("GEMM_FP16_WMMA");
    const int warps = ((m + WMMA_M - 1) / WMMA_M) * ((n + WMMA_N - 1) / WMMA_N);
    const int threads = 128;
    const int blocks = (warps * 32 + threads - 1) / threads;
    gemm_fp16_kernel<<<blocks, threads, 0, stream>>>(a, b, c, m, n, k);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace tensorfleet
