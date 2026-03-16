#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "tensorfleet/export.h"

namespace tensorfleet {

class MemoryPool;

enum class DType { kFloat32 = 0, kFloat16 = 1, kInt8 = 2 };
enum class Device { kCPU = 0, kCUDA = 1 };

class TF_API Tensor {
public:
    Tensor(std::vector<int64_t> shape, DType dtype, Device device, MemoryPool* pool = nullptr);
    Tensor(Tensor&&) noexcept;
    Tensor& operator=(Tensor&&) noexcept;
    ~Tensor();

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    void* data() const;
    size_t nbytes() const;
    size_t numel() const;
    DType dtype() const;
    Device device() const;
    const std::vector<int64_t>& shape() const;

    Tensor to(Device target, cudaStream_t stream = 0) const;
    Tensor cast(DType target_dtype, cudaStream_t stream = 0) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tensorfleet
