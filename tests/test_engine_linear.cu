#include <gtest/gtest.h>

#include <cuda_runtime.h>
#include <zlib.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "tensorfleet/engine.h"
#include "tensorfleet/tensor.h"

using tensorfleet::DType;
using tensorfleet::Device;
using tensorfleet::InferenceEngine;
using tensorfleet::Tensor;

namespace {

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

void push_u32(std::vector<uint8_t>* out, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out->insert(out->end(), p, p + sizeof(v));
}

void push_i64(std::vector<uint8_t>* out, int64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out->insert(out->end(), p, p + sizeof(v));
}

void push_bytes(std::vector<uint8_t>* out, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    out->insert(out->end(), p, p + n);
}

std::string write_linear_model_file() {
    std::vector<uint8_t> payload;

    // Header
    payload.push_back('T');
    payload.push_back('F');
    payload.push_back('L');
    payload.push_back('F');
    push_u32(&payload, 1U);   // version
    push_u32(&payload, 1U);   // num layers
    push_u32(&payload, 0U);   // flags
    for (int i = 0; i < 16; ++i) {
        payload.push_back(0);
    }

    // Layer 0: Linear with W and bias
    push_u32(&payload, 0U);   // Layer::kLinear
    push_u32(&payload, 2U);   // two params

    // Weight tensor shape [4, 3]
    push_u32(&payload, 2U);   // ndim
    push_i64(&payload, 4);
    push_i64(&payload, 3);
    push_u32(&payload, static_cast<uint32_t>(DType::kFloat32));
    const float w[12] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f,
    };
    push_bytes(&payload, w, sizeof(w));

    // Bias tensor shape [3]
    push_u32(&payload, 1U);   // ndim
    push_i64(&payload, 3);
    push_u32(&payload, static_cast<uint32_t>(DType::kFloat32));
    const float b[3] = {0.5f, 1.5f, 2.5f};
    push_bytes(&payload, b, sizeof(b));

    const uint32_t crc = static_cast<uint32_t>(crc32(0, payload.data(), static_cast<uInt>(payload.size())));

    const std::string path = "linear_test_model.tflf";
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    out.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    return path;
}

}  // namespace

TEST(EngineLinearTest, LinearProducesCorrectShapeAndBias) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    const std::string path = write_linear_model_file();

    InferenceEngine::Config cfg;
    cfg.model_path = path;
    cfg.num_streams = 2;
    InferenceEngine engine(cfg);

    Tensor in_cpu({2, 4}, DType::kFloat32, Device::kCPU);
    float* x = static_cast<float*>(in_cpu.data());
    x[0] = 1.0f; x[1] = 2.0f; x[2] = 3.0f; x[3] = 4.0f;
    x[4] = 2.0f; x[5] = 1.0f; x[6] = 0.0f; x[7] = 1.0f;

    Tensor in = in_cpu.to(Device::kCUDA);
    Tensor out = engine.infer(in);
    Tensor out_cpu = out.to(Device::kCPU);

    ASSERT_EQ(out_cpu.shape().size(), 2U);
    EXPECT_EQ(out_cpu.shape()[0], 2);
    EXPECT_EQ(out_cpu.shape()[1], 3);

    const float* y = static_cast<const float*>(out_cpu.data());
    // row0 * W + b = [70.5, 81.5, 92.5]
    EXPECT_NEAR(y[0], 70.5f, 1e-3f);
    EXPECT_NEAR(y[1], 81.5f, 1e-3f);
    EXPECT_NEAR(y[2], 92.5f, 1e-3f);
    // row1 * W + b = [16.5, 20.5, 24.5]
    EXPECT_NEAR(y[3], 16.5f, 1e-3f);
    EXPECT_NEAR(y[4], 20.5f, 1e-3f);
    EXPECT_NEAR(y[5], 24.5f, 1e-3f);
}
