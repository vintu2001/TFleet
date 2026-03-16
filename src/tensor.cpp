#include "tensorfleet/tensor.h"

#include <cuda_fp16.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/memory_pool.h"

namespace tensorfleet {
namespace {

size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::kFloat32:
            return sizeof(float);
        case DType::kFloat16:
            return sizeof(half);
        case DType::kInt8:
            return sizeof(int8_t);
    }
    throw std::invalid_argument("Unsupported dtype");
}

size_t compute_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return 1;
    }
    size_t total = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            throw std::invalid_argument("Tensor shape must contain only positive dimensions");
        }
        const size_t u_dim = static_cast<size_t>(dim);
        if (total > std::numeric_limits<size_t>::max() / u_dim) {
            throw std::overflow_error("Tensor element count overflow");
        }
        total *= u_dim;
    }
    return total;
}

void* cpu_alloc(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    void* ptr = nullptr;
    constexpr size_t kAlignment = 64;
    if (posix_memalign(&ptr, kAlignment, bytes) != 0) {
        throw std::bad_alloc();
    }
    return ptr;
}

}  // namespace

struct Tensor::Impl {
    std::vector<int64_t> shape;
    DType dtype = DType::kFloat32;
    Device device = Device::kCPU;
    MemoryPool* pool = nullptr;
    void* data = nullptr;
    size_t numel = 0;
    size_t nbytes = 0;
};

Tensor::Tensor(std::vector<int64_t> shape, DType dtype, Device device, MemoryPool* pool)
    : impl_(std::make_unique<Impl>()) {
    impl_->shape = std::move(shape);
    impl_->dtype = dtype;
    impl_->device = device;
    impl_->pool = pool;
    impl_->numel = compute_numel(impl_->shape);
    const size_t elem_size = dtype_size(dtype);
    if (impl_->numel > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::overflow_error("Tensor byte size overflow");
    }
    impl_->nbytes = impl_->numel * elem_size;

    if (impl_->device == Device::kCUDA) {
        if (impl_->pool != nullptr) {
            impl_->data = impl_->pool->allocate(impl_->nbytes);
        } else {
            CUDA_CHECK(cudaMalloc(&impl_->data, impl_->nbytes));
        }
    } else {
        impl_->data = cpu_alloc(impl_->nbytes);
    }
}

Tensor::Tensor(Tensor&&) noexcept = default;
Tensor& Tensor::operator=(Tensor&&) noexcept = default;

Tensor::~Tensor() {
    if (!impl_ || impl_->data == nullptr) {
        return;
    }

    if (impl_->device == Device::kCUDA) {
        if (impl_->pool != nullptr) {
            impl_->pool->deallocate(impl_->data);
        } else {
            cudaFree(impl_->data);
        }
    } else {
        std::free(impl_->data);
    }
}

void* Tensor::data() const { return impl_->data; }
size_t Tensor::nbytes() const { return impl_->nbytes; }
size_t Tensor::numel() const { return impl_->numel; }
DType Tensor::dtype() const { return impl_->dtype; }
Device Tensor::device() const { return impl_->device; }
const std::vector<int64_t>& Tensor::shape() const { return impl_->shape; }

Tensor Tensor::to(Device target, cudaStream_t stream) const {
    Tensor out(impl_->shape, impl_->dtype, target, nullptr);
    if (impl_->nbytes == 0) {
        return out;
    }

    if (impl_->device == target) {
        if (target == Device::kCUDA) {
            CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->data, impl_->nbytes, cudaMemcpyDeviceToDevice,
                                       stream));
        } else {
            std::memcpy(out.data(), impl_->data, impl_->nbytes);
        }
        return out;
    }

    cudaMemcpyKind kind = cudaMemcpyDefault;
    if (impl_->device == Device::kCPU && target == Device::kCUDA) {
        kind = cudaMemcpyHostToDevice;
    } else if (impl_->device == Device::kCUDA && target == Device::kCPU) {
        kind = cudaMemcpyDeviceToHost;
    }

    CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->data, impl_->nbytes, kind, stream));
    if (target == Device::kCPU) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return out;
}

Tensor Tensor::cast(DType target_dtype, cudaStream_t stream) const {
    if (target_dtype == impl_->dtype) {
        return this->to(impl_->device, stream);
    }

    Tensor host = this->to(Device::kCPU, stream);
    Tensor out_host(impl_->shape, target_dtype, Device::kCPU);

    if (impl_->dtype == DType::kFloat32 && target_dtype == DType::kFloat16) {
        const float* src = static_cast<const float*>(host.data());
        auto* dst = static_cast<half*>(out_host.data());
        for (size_t i = 0; i < impl_->numel; ++i) {
            dst[i] = __float2half(src[i]);
        }
    } else if (impl_->dtype == DType::kFloat16 && target_dtype == DType::kFloat32) {
        const half* src = static_cast<const half*>(host.data());
        auto* dst = static_cast<float*>(out_host.data());
        for (size_t i = 0; i < impl_->numel; ++i) {
            dst[i] = __half2float(src[i]);
        }
    } else {
        throw std::invalid_argument("Unsupported cast pair");
    }

    if (impl_->device == Device::kCUDA) {
        return out_host.to(Device::kCUDA, stream);
    }
    return out_host;
}

}  // namespace tensorfleet
