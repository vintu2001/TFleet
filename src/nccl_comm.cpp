#include "tensorfleet/nccl_comm.h"

#include <stdexcept>

#include "tensorfleet/cuda_check.h"
#include "tensorfleet/nvtx_helpers.h"

namespace tensorfleet {

NCCLCommunicator::NCCLCommunicator(int world_size, int rank, ncclUniqueId id)
    : bucket_buffer_({static_cast<int64_t>(25ULL * 1024ULL * 1024ULL / sizeof(float))}, DType::kFloat32,
                     Device::kCUDA) {
#if TENSORFLEET_HAS_NCCL
    NCCL_CHECK(ncclCommInitRank(&comm_, world_size, id, rank));
    CUDA_CHECK(cudaStreamCreateWithFlags(&nccl_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
#else
    (void)world_size;
    (void)rank;
    (void)id;
    throw std::runtime_error("TensorFleet built without NCCL support");
#endif
}

NCCLCommunicator::~NCCLCommunicator() {
#if TENSORFLEET_HAS_NCCL
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
    cudaStreamDestroy(nccl_stream_);
    ncclCommDestroy(comm_);
#endif
}

void NCCLCommunicator::all_reduce(Tensor& tensor, ncclRedOp_t op) {
#if TENSORFLEET_HAS_NCCL
    NCCL_CHECK(ncclAllReduce(tensor.data(), tensor.data(), tensor.nbytes() / sizeof(float), ncclFloat,
                             op, comm_, nccl_stream_));
#else
    (void)tensor;
    (void)op;
    throw std::runtime_error("NCCL is disabled");
#endif
}

void NCCLCommunicator::all_reduce_bucketed(std::vector<Tensor>& tensors, size_t bucket_size_bytes,
                                           ncclRedOp_t op) {
#if TENSORFLEET_HAS_NCCL
    TF_NVTX_RANGE("NCCL_AllReduce_Bucketed");

    size_t offset = 0;
    CUDA_CHECK(cudaEventRecord(start_, nccl_stream_));

    for (auto& tensor : tensors) {
        const size_t bytes = tensor.nbytes();
        if (offset + bytes > bucket_size_bytes && offset > 0) {
            NCCL_CHECK(ncclAllReduce(bucket_buffer_.data(), bucket_buffer_.data(),
                                     offset / sizeof(float), ncclFloat, op, comm_, nccl_stream_));
            offset = 0;
        }

        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(bucket_buffer_.data()) + offset, tensor.data(), bytes,
                                   cudaMemcpyDeviceToDevice, nccl_stream_));
        offset += bytes;
    }

    if (offset > 0) {
        NCCL_CHECK(ncclAllReduce(bucket_buffer_.data(), bucket_buffer_.data(), offset / sizeof(float),
                                 ncclFloat, op, comm_, nccl_stream_));
    }

    CUDA_CHECK(cudaEventRecord(stop_, nccl_stream_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
    last_latency_us_ = static_cast<double>(elapsed_ms) * 1000.0;
#else
    (void)tensors;
    (void)bucket_size_bytes;
    (void)op;
    throw std::runtime_error("NCCL is disabled");
#endif
}

void NCCLCommunicator::broadcast(Tensor& tensor, int root) {
#if TENSORFLEET_HAS_NCCL
    NCCL_CHECK(ncclBroadcast(tensor.data(), tensor.data(), tensor.nbytes() / sizeof(float), ncclFloat,
                             root, comm_, nccl_stream_));
#else
    (void)tensor;
    (void)root;
    throw std::runtime_error("NCCL is disabled");
#endif
}

void NCCLCommunicator::synchronize() {
#if TENSORFLEET_HAS_NCCL
    CUDA_CHECK(cudaStreamSynchronize(nccl_stream_));
#else
    throw std::runtime_error("NCCL is disabled");
#endif
}

double NCCLCommunicator::last_sync_latency_us() const { return last_latency_us_; }

}  // namespace tensorfleet
