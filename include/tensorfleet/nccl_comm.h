#pragma once

#include <cuda_runtime.h>

#if __has_include(<nccl.h>)
    #include <nccl.h>
#else
    typedef void* ncclComm_t;
    struct ncclUniqueId {
        char internal[128];
    };
    enum ncclRedOp_t {
        ncclSum = 0,
    };
#endif

#include <cstddef>
#include <vector>

#include "tensorfleet/export.h"
#include "tensorfleet/tensor.h"

namespace tensorfleet {

class TF_API NCCLCommunicator {
public:
    NCCLCommunicator(int world_size, int rank, ncclUniqueId id);
    ~NCCLCommunicator();

    void all_reduce(Tensor& tensor, ncclRedOp_t op = ncclSum);
    void all_reduce_bucketed(std::vector<Tensor>& tensors,
                             size_t bucket_size_bytes = 25ULL * 1024ULL * 1024ULL,
                             ncclRedOp_t op = ncclSum);
    void broadcast(Tensor& tensor, int root = 0);
    void synchronize();

    double last_sync_latency_us() const;

    NCCLCommunicator(const NCCLCommunicator&) = delete;
    NCCLCommunicator& operator=(const NCCLCommunicator&) = delete;

private:
    ncclComm_t comm_{};
    cudaStream_t nccl_stream_{};
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
    Tensor bucket_buffer_;
    double last_latency_us_ = 0.0;
};

}  // namespace tensorfleet
