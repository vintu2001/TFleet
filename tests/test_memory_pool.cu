#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include "tensorfleet/memory_pool.h"

using tensorfleet::MemoryPool;

namespace {

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

}  // namespace

TEST(MemoryPoolTest, AllocDeallocUpdatesStats) {
    if (!cuda_available()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    MemoryPool pool(16ULL * 1024ULL * 1024ULL);
    void* p1 = pool.allocate(1024);
    void* p2 = pool.allocate(2048);

    auto s1 = pool.stats();
    EXPECT_GE(s1.current_usage, 3072U);
    EXPECT_EQ(s1.num_allocations, 2U);

    pool.deallocate(p1);
    pool.deallocate(p2);

    auto s2 = pool.stats();
    EXPECT_EQ(s2.current_usage, 0U);
}
