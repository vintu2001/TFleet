#pragma once

#include <stddef.h>
#include <stdint.h>

#include "tensorfleet/export.h"

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct TFEngineHandle TFEngineHandle;

TF_API int tf_engine_create(const char* model_path, int max_batch_size, int use_fp16, int num_streams,
                            size_t memory_pool_bytes, TFEngineHandle** out_handle,
                            char* error_buffer, size_t error_buffer_size);

TF_API void tf_engine_destroy(TFEngineHandle* handle);

TF_API int tf_engine_load_model(TFEngineHandle* handle, const char* model_path,
                                char* error_buffer, size_t error_buffer_size);

TF_API int tf_engine_infer_f32(TFEngineHandle* handle, const float* input, int64_t rows, int64_t cols,
                               float* output, int64_t output_elements, int64_t* written_elements,
                               char* error_buffer, size_t error_buffer_size);

#if defined(__cplusplus)
}
#endif
