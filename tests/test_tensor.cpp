#include <gtest/gtest.h>

#include <cuda_runtime.h>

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

TEST(TensorTest, CreatesCpuTensor) {
    Tensor t({2, 3, 4}, DType::kFloat32, Device::kCPU);
    EXPECT_EQ(t.numel(), 24U);
    EXPECT_EQ(t.nbytes(), 24U * sizeof(float));
    EXPECT_EQ(t.shape().size(), 3U);
}

TEST(TensorTest, CpuToCudaAndBack) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    Tensor cpu({8}, DType::kFloat32, Device::kCPU);
    auto* p = static_cast<float*>(cpu.data());
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<float>(i + 1);
    }

    Tensor gpu = cpu.to(Device::kCUDA);
    Tensor out = gpu.to(Device::kCPU);

    const auto* q = static_cast<const float*>(out.data());
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(q[i], static_cast<float>(i + 1));
    }
}
