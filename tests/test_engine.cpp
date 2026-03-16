#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <fstream>
#include <vector>

#include "tensorfleet/engine.h"

using tensorfleet::InferenceEngine;

namespace {

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

}  // namespace

TEST(EngineTest, RejectsMissingModel) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    InferenceEngine::Config cfg;
    cfg.model_path = "missing_model.tflf";
    EXPECT_THROW({ InferenceEngine engine(cfg); }, std::runtime_error);
}

TEST(EngineTest, RejectsInvalidMagic) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    const char* path = "bad_model.tflf";
    {
        std::ofstream out(path, std::ios::binary);
        std::vector<unsigned char> payload = {'B', 'A', 'D', '!'};
        payload.resize(64, 0);
        uint32_t crc = 0;
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        out.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    }

    InferenceEngine::Config cfg;
    InferenceEngine engine(cfg);
    EXPECT_THROW(engine.load_model(path), std::runtime_error);
}
