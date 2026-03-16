#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/kernels.h"
#include "tensorfleet/tensor.h"

using tensorfleet::DType;
using tensorfleet::Device;
using tensorfleet::Tensor;

namespace {

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

}  // namespace

TEST(KernelTest, AddBiasAppliesPerColumn) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    Tensor out_cpu({2, 3}, DType::kFloat32, Device::kCPU);
    auto* out_data = static_cast<float*>(out_cpu.data());
    for (int i = 0; i < 6; ++i) {
        out_data[i] = static_cast<float>(i);
    }

    Tensor bias_cpu({3}, DType::kFloat32, Device::kCPU);
    auto* b = static_cast<float*>(bias_cpu.data());
    b[0] = 0.5f;
    b[1] = 1.5f;
    b[2] = 2.5f;

    Tensor out = out_cpu.to(Device::kCUDA);
    Tensor bias = bias_cpu.to(Device::kCUDA);

    tensorfleet::launch_add_bias(static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), 2, 3,
                                 0);

    Tensor out_back = out.to(Device::kCPU);
    const auto* r = static_cast<const float*>(out_back.data());

    EXPECT_FLOAT_EQ(r[0], 0.5f);
    EXPECT_FLOAT_EQ(r[1], 2.5f);
    EXPECT_FLOAT_EQ(r[2], 4.5f);
    EXPECT_FLOAT_EQ(r[3], 3.5f);
    EXPECT_FLOAT_EQ(r[4], 5.5f);
    EXPECT_FLOAT_EQ(r[5], 7.5f);
}

TEST(KernelTest, Fp16GemmMatchesExpectedFor16x16) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int M = 16;
    constexpr int N = 16;
    constexpr int K = 16;

    std::vector<half> a_host(M * K);
    std::vector<half> b_host(K * N);
    for (int i = 0; i < M * K; ++i) {
        a_host[static_cast<size_t>(i)] = __float2half(1.0f);
    }
    for (int i = 0; i < K * N; ++i) {
        b_host[static_cast<size_t>(i)] = __float2half(1.0f);
    }

    Tensor a({M, K}, DType::kFloat16, Device::kCUDA);
    Tensor b({K, N}, DType::kFloat16, Device::kCUDA);
    Tensor c({M, N}, DType::kFloat32, Device::kCUDA);

    CUDA_CHECK(cudaMemcpy(a.data(), a_host.data(), a_host.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.data(), b_host.data(), b_host.size() * sizeof(half), cudaMemcpyHostToDevice));

    tensorfleet::launch_gemm_fp16(static_cast<const half*>(a.data()), static_cast<const half*>(b.data()),
                                  static_cast<float*>(c.data()), M, N, K, 0);

    Tensor c_cpu = c.to(Device::kCPU);
    const auto* out = static_cast<const float*>(c_cpu.data());
    for (int i = 0; i < M * N; ++i) {
        EXPECT_NEAR(out[i], 16.0f, 1e-2f);
    }
}
