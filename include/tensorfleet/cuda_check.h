#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

#if __has_include(<nccl.h>)
    #include <nccl.h>
#else
    typedef int ncclResult_t;
    constexpr int ncclSuccess = 0;
    inline const char* ncclGetErrorString(ncclResult_t) { return "NCCL unavailable"; }
#endif

#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                  \
        const cudaError_t _err = (call);                                                  \
        if (_err != cudaSuccess) {                                                        \
            throw std::runtime_error(std::string("CUDA error in ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + " - " +                  \
                                     cudaGetErrorString(_err));                           \
        }                                                                                 \
    } while (0)

#define CUBLAS_CHECK(call)                                                                 \
    do {                                                                                   \
        const cublasStatus_t _st = (call);                                                 \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                \
            throw std::runtime_error(std::string("cuBLAS error in ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + " - code " +              \
                                     std::to_string(static_cast<int>(_st)));               \
        }                                                                                  \
    } while (0)

#define NCCL_CHECK(call)                                                                   \
    do {                                                                                   \
        const ncclResult_t _res = (call);                                                  \
        if (_res != ncclSuccess) {                                                         \
            throw std::runtime_error(std::string("NCCL error in ") + __FILE__ + ":" +   \
                                     std::to_string(__LINE__) + " - " +                   \
                                     ncclGetErrorString(_res));                            \
        }                                                                                  \
    } while (0)

inline void cuda_check_last_error(const char* file, int line) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel launch error in ") + file + ":" +
                                 std::to_string(line) + " - " + cudaGetErrorString(err));
    }
}

#define CUDA_CHECK_LAST_ERROR() cuda_check_last_error(__FILE__, __LINE__)
