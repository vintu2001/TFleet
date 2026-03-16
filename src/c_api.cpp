#include "tensorfleet/c_api.h"

#include <cstring>
#include <limits>
#include <string>

#include "tensorfleet/engine.h"

namespace {

void set_error(char* error_buffer, size_t error_buffer_size, const std::string& message) {
    if (error_buffer == nullptr || error_buffer_size == 0) {
        return;
    }

    const size_t max_copy = error_buffer_size - 1;
    const size_t n = message.size() < max_copy ? message.size() : max_copy;
    std::memcpy(error_buffer, message.data(), n);
    error_buffer[n] = '\0';
}

bool checked_mul_int64(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0 || out == nullptr) {
        return false;
    }
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) {
        return false;
    }
    *out = a * b;
    return true;
}

}  // namespace

struct TFEngineHandle {
    tensorfleet::InferenceEngine engine;

    explicit TFEngineHandle(const tensorfleet::InferenceEngine::Config& cfg) : engine(cfg) {}
};

extern "C" {

int tf_engine_create(const char* model_path, int max_batch_size, int use_fp16, int num_streams,
                     size_t memory_pool_bytes, TFEngineHandle** out_handle,
                     char* error_buffer, size_t error_buffer_size) {
    if (out_handle == nullptr) {
        set_error(error_buffer, error_buffer_size, "out_handle must not be null");
        return 1;
    }
    if (max_batch_size <= 0 || num_streams <= 0 || memory_pool_bytes == 0) {
        set_error(error_buffer, error_buffer_size,
                  "max_batch_size, num_streams, and memory_pool_bytes must be > 0");
        return 1;
    }

    try {
        tensorfleet::InferenceEngine::Config cfg;
        cfg.max_batch_size = max_batch_size;
        cfg.use_fp16 = use_fp16 != 0;
        cfg.num_streams = num_streams;
        cfg.memory_pool_bytes = memory_pool_bytes;
        cfg.model_path = model_path == nullptr ? "" : std::string(model_path);

        *out_handle = new TFEngineHandle(cfg);
        return 0;
    } catch (const std::exception& ex) {
        set_error(error_buffer, error_buffer_size, ex.what());
        return 1;
    } catch (...) {
        set_error(error_buffer, error_buffer_size, "Unknown error in tf_engine_create");
        return 1;
    }
}

void tf_engine_destroy(TFEngineHandle* handle) { delete handle; }

int tf_engine_load_model(TFEngineHandle* handle, const char* model_path,
                         char* error_buffer, size_t error_buffer_size) {
    if (handle == nullptr || model_path == nullptr) {
        set_error(error_buffer, error_buffer_size, "handle and model_path must not be null");
        return 1;
    }

    try {
        handle->engine.load_model(model_path);
        return 0;
    } catch (const std::exception& ex) {
        set_error(error_buffer, error_buffer_size, ex.what());
        return 1;
    } catch (...) {
        set_error(error_buffer, error_buffer_size, "Unknown error in tf_engine_load_model");
        return 1;
    }
}

int tf_engine_infer_f32(TFEngineHandle* handle, const float* input, int64_t rows, int64_t cols,
                        float* output, int64_t output_elements, int64_t* written_elements,
                        char* error_buffer, size_t error_buffer_size) {
    if (handle == nullptr || input == nullptr || output == nullptr || written_elements == nullptr) {
        set_error(error_buffer, error_buffer_size,
                  "handle, input, output, and written_elements must not be null");
        return 1;
    }
    if (rows <= 0 || cols <= 0 || output_elements <= 0) {
        set_error(error_buffer, error_buffer_size, "rows, cols, and output_elements must be > 0");
        return 1;
    }

    try {
        tensorfleet::Tensor host_input({rows, cols}, tensorfleet::DType::kFloat32, tensorfleet::Device::kCPU);
        int64_t input_count_i64 = 0;
        if (!checked_mul_int64(rows, cols, &input_count_i64)) {
            set_error(error_buffer, error_buffer_size, "rows * cols overflow");
            return 1;
        }

        const size_t input_count = static_cast<size_t>(input_count_i64);
        if (input_count > std::numeric_limits<size_t>::max() / sizeof(float)) {
            set_error(error_buffer, error_buffer_size, "input byte size overflow");
            return 1;
        }
        std::memcpy(host_input.data(), input, input_count * sizeof(float));

        tensorfleet::Tensor device_input = host_input.to(tensorfleet::Device::kCUDA);
        tensorfleet::Tensor device_output = handle->engine.infer(device_input);
        tensorfleet::Tensor host_output = device_output.to(tensorfleet::Device::kCPU);

        const int64_t out_count = static_cast<int64_t>(host_output.numel());
        if (out_count > output_elements) {
            set_error(error_buffer, error_buffer_size, "output buffer too small");
            return 1;
        }

        if (out_count < 0 || static_cast<size_t>(out_count) > std::numeric_limits<size_t>::max() / sizeof(float)) {
            set_error(error_buffer, error_buffer_size, "output byte size overflow");
            return 1;
        }

        std::memcpy(output, host_output.data(), static_cast<size_t>(out_count) * sizeof(float));
        *written_elements = out_count;
        return 0;
    } catch (const std::exception& ex) {
        set_error(error_buffer, error_buffer_size, ex.what());
        return 1;
    } catch (...) {
        set_error(error_buffer, error_buffer_size, "Unknown error in tf_engine_infer_f32");
        return 1;
    }
}

}  // extern "C"
