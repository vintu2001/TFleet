#include "tensorfleet/engine.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/kernels.h"
#include "tensorfleet/nvtx_helpers.h"

namespace tensorfleet {
namespace {

uint32_t read_u32(std::istream& in) {
    uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading uint32");
    }
    return value;
}

int64_t read_i64(std::istream& in) {
    int64_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading int64");
    }
    return value;
}

void validate_tensor_dtype(DType dtype) {
    if (dtype != DType::kFloat32 && dtype != DType::kFloat16 && dtype != DType::kInt8) {
        throw std::runtime_error("Unsupported tensor dtype in model file");
    }
}

int checked_dim_to_int(int64_t value, const char* name) {
    if (value <= 0 || value > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string("Invalid dimension for ") + name);
    }
    return static_cast<int>(value);
}

}  // namespace

InferenceEngine::InferenceEngine(const Config& config) : config_(config) {
    if (config_.num_streams <= 0) {
        throw std::invalid_argument("num_streams must be > 0");
    }

    pool_ = std::make_unique<MemoryPool>(config_.memory_pool_bytes);
    streams_.resize(static_cast<size_t>(config_.num_streams));
    for (auto& stream : streams_) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    events_.resize(static_cast<size_t>(config_.num_streams));
    for (auto& event : events_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }

    if (!config_.model_path.empty()) {
        load_model(config_.model_path);
    }
}

InferenceEngine::~InferenceEngine() {
    for (auto& event : events_) {
        cudaEventDestroy(event);
    }
    for (auto& stream : streams_) {
        cudaStreamDestroy(stream);
    }
}

void InferenceEngine::load_model(const std::string& path) {
    TF_NVTX_RANGE("InferenceEngine::load_model");

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open model file: " + path);
    }

    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < 24 + sizeof(uint32_t)) {
        throw std::runtime_error("Model file too small");
    }

    const size_t payload_size = bytes.size() - sizeof(uint32_t);
    uint32_t stored_crc = 0;
    std::memcpy(&stored_crc, bytes.data() + payload_size, sizeof(uint32_t));
    const uint32_t calc_crc = static_cast<uint32_t>(
        crc32(0, bytes.data(), static_cast<uInt>(payload_size)));
    if (stored_crc != calc_crc) {
        throw std::runtime_error("Model CRC32 mismatch");
    }

    std::string payload(reinterpret_cast<const char*>(bytes.data()), payload_size);
    std::istringstream data(payload, std::ios::in | std::ios::binary);

    std::array<char, 4> magic{};
    data.read(magic.data(), magic.size());
    if (magic != std::array<char, 4>{'T', 'F', 'L', 'F'}) {
        throw std::runtime_error("Invalid model magic");
    }

    model_meta_.format_version = read_u32(data);
    if (model_meta_.format_version != 1U) {
        throw std::runtime_error("Unsupported model version");
    }
    const uint32_t num_layers = read_u32(data);
    model_meta_.flags = read_u32(data);

    std::array<char, 16> reserved{};
    data.read(reserved.data(), reserved.size());

    layers_.clear();
    max_activation_bytes_ = 0;

    for (uint32_t i = 0; i < num_layers; ++i) {
        Layer layer;
        layer.type = static_cast<Layer::Type>(read_u32(data));
        const uint32_t nparams = read_u32(data);

        layer.input_stream = static_cast<int>(i % static_cast<uint32_t>(config_.num_streams));
        layer.output_stream = static_cast<int>((i + 1) % static_cast<uint32_t>(config_.num_streams));

        layer.params.reserve(nparams);
        for (uint32_t p = 0; p < nparams; ++p) {
            const uint32_t ndim = read_u32(data);
            std::vector<int64_t> shape(ndim);
            for (uint32_t d = 0; d < ndim; ++d) {
                shape[d] = read_i64(data);
            }

            const DType dtype = static_cast<DType>(read_u32(data));
            validate_tensor_dtype(dtype);
            Tensor t(std::move(shape), dtype, Device::kCUDA, pool_.get());

            const size_t bytes_to_read = t.nbytes();
            std::vector<uint8_t> host(bytes_to_read);
            data.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(bytes_to_read));
            if (!data) {
                throw std::runtime_error("Corrupt model data while reading tensor payload");
            }

            CUDA_CHECK(cudaMemcpyAsync(t.data(), host.data(), bytes_to_read, cudaMemcpyHostToDevice,
                                       streams_[static_cast<size_t>(layer.input_stream)]));

            if (config_.use_fp16 && layer.type == Layer::Type::kLinear && dtype == DType::kFloat32) {
                t = t.cast(DType::kFloat16, streams_[static_cast<size_t>(layer.input_stream)]);
            }

            layer.params.emplace_back(std::move(t));
            max_activation_bytes_ = std::max(max_activation_bytes_, bytes_to_read);
        }

        layers_.emplace_back(std::move(layer));
    }

    for (auto& stream : streams_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

Tensor InferenceEngine::infer(const Tensor& input) {
    TF_NVTX_RANGE("InferenceEngine::infer");

    if (layers_.empty()) {
        throw std::runtime_error("No layers loaded. Call load_model() first.");
    }
    if (input.device() != Device::kCUDA || input.dtype() != DType::kFloat32) {
        throw std::invalid_argument("Input tensor must be CUDA float32");
    }
    if (input.shape().empty()) {
        throw std::invalid_argument("Input must be at least rank-1");
    }
    if (input.shape()[0] > static_cast<int64_t>(config_.max_batch_size)) {
        throw std::invalid_argument("Input batch size exceeds max_batch_size");
    }

    Tensor current = input.to(Device::kCUDA);

    for (size_t i = 0; i < layers_.size(); ++i) {
        Layer& layer = layers_[i];
        cudaStream_t stream = streams_[static_cast<size_t>(layer.input_stream)];
        Tensor next({1}, DType::kFloat32, Device::kCUDA, pool_.get());

        if (layer.type == Layer::Type::kLinear) {
            if (layer.params.empty()) {
                throw std::runtime_error("Linear layer missing weights");
            }
            const Tensor& w = layer.params[0];
            if (current.shape().size() != 2 || w.shape().size() != 2) {
                throw std::runtime_error("Linear layer expects rank-2 tensors");
            }
            const int m = checked_dim_to_int(current.shape()[0], "M");
            const int k = checked_dim_to_int(current.shape()[1], "K");
            const int w_k = checked_dim_to_int(w.shape()[0], "W.K");
            const int n = checked_dim_to_int(w.shape()[1], "N");
            if (k != w_k) {
                throw std::runtime_error("Linear layer shape mismatch: input K must match weight rows");
            }

            next = Tensor({current.shape()[0], w.shape()[1]}, DType::kFloat32, Device::kCUDA, pool_.get());
            const bool wmma_safe = (m % 16 == 0) && (n % 16 == 0) && (k % 16 == 0);
            if (config_.use_fp16 && w.dtype() == DType::kFloat16 && wmma_safe) {
                Tensor act_fp16 = current.cast(DType::kFloat16, stream);
                launch_gemm_fp16(static_cast<const half*>(act_fp16.data()),
                                 static_cast<const half*>(w.data()),
                                 static_cast<float*>(next.data()), m, n, k, stream);
            } else {
                if (w.dtype() == DType::kFloat16) {
                    Tensor w_fp32 = w.cast(DType::kFloat32, stream);
                    launch_gemm(static_cast<const float*>(current.data()),
                                static_cast<const float*>(w_fp32.data()),
                                static_cast<float*>(next.data()), m, n, k, stream);
                } else if (w.dtype() == DType::kFloat32) {
                    launch_gemm(static_cast<const float*>(current.data()),
                                static_cast<const float*>(w.data()),
                                static_cast<float*>(next.data()), m, n, k, stream);
                } else {
                    throw std::runtime_error("Unsupported weight dtype for FP32 path");
                }
            }

            if (layer.params.size() > 1) {
                const Tensor& bias = layer.params[1];
                if (bias.shape().size() != 1 || checked_dim_to_int(bias.shape()[0], "bias") != n ||
                    bias.dtype() != DType::kFloat32) {
                    throw std::runtime_error("Linear bias must be float32 with shape [N]");
                }
                launch_add_bias(static_cast<float*>(next.data()),
                                static_cast<const float*>(bias.data()), m, n, stream);
            }
        } else if (layer.type == Layer::Type::kReLU) {
            next = Tensor(current.shape(), DType::kFloat32, Device::kCUDA, pool_.get());
            launch_relu(static_cast<const float*>(current.data()), static_cast<float*>(next.data()),
                        static_cast<int>(current.numel()), stream);
        } else if (layer.type == Layer::Type::kSoftmax) {
            if (current.shape().size() != 2) {
                throw std::runtime_error("Softmax layer expects rank-2 tensor");
            }
            next = Tensor(current.shape(), DType::kFloat32, Device::kCUDA, pool_.get());
            launch_softmax(static_cast<const float*>(current.data()), static_cast<float*>(next.data()),
                           static_cast<int>(current.shape()[0]), static_cast<int>(current.shape()[1]),
                           stream);
        } else if (layer.type == Layer::Type::kLayerNorm) {
            if (layer.params.size() < 2 || current.shape().size() != 2) {
                throw std::runtime_error("LayerNorm expects gamma and beta params");
            }
            next = Tensor(current.shape(), DType::kFloat32, Device::kCUDA, pool_.get());
            launch_layernorm(static_cast<const float*>(current.data()),
                             static_cast<const float*>(layer.params[0].data()),
                             static_cast<const float*>(layer.params[1].data()),
                             static_cast<float*>(next.data()), static_cast<int>(current.shape()[0]),
                             static_cast<int>(current.shape()[1]), 1e-5f, stream);
        } else {
            throw std::runtime_error("Unknown layer type");
        }

        if (layer.output_stream != layer.input_stream) {
            cudaEvent_t event = events_[static_cast<size_t>(layer.input_stream)];
            CUDA_CHECK(cudaEventRecord(event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(streams_[static_cast<size_t>(layer.output_stream)], event));
        }

        current = std::move(next);
    }

    for (auto& stream : streams_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return current;
}

}  // namespace tensorfleet
