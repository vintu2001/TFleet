#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tensorfleet/export.h"
#include "tensorfleet/memory_pool.h"
#include "tensorfleet/tensor.h"

namespace tensorfleet {

class TF_API InferenceEngine {
public:
    struct Config {
        int max_batch_size = 32;
        bool use_fp16 = false;
        int num_streams = 2;
        size_t memory_pool_bytes = 512ULL * 1024ULL * 1024ULL;
        std::string model_path;
    };

    explicit InferenceEngine(const Config& config);
    ~InferenceEngine();

    void load_model(const std::string& path);
    Tensor infer(const Tensor& input);

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

private:
    struct Layer {
        enum class Type : uint32_t { kLinear = 0, kReLU = 1, kSoftmax = 2, kLayerNorm = 3 };
        Type type = Type::kReLU;
        std::vector<Tensor> params;
        int input_stream = 0;
        int output_stream = 0;
    };

    struct ModelMeta {
        uint32_t format_version = 0;
        uint32_t flags = 0;
    };

    Config config_;
    ModelMeta model_meta_;
    std::vector<Layer> layers_;
    std::vector<cudaStream_t> streams_;
    std::vector<cudaEvent_t> events_;
    std::unique_ptr<MemoryPool> pool_;
    size_t max_activation_bytes_ = 0;
};

}  // namespace tensorfleet
