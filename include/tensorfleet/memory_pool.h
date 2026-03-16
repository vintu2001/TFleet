#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

#include "tensorfleet/export.h"

namespace tensorfleet {

class TF_API MemoryPool {
public:
    struct Stats {
        size_t total_allocated = 0;
        size_t peak_usage = 0;
        size_t current_usage = 0;
        size_t num_allocations = 0;
        double fragmentation_ratio = 0.0;
    };

    explicit MemoryPool(size_t initial_size_bytes = 256ULL * 1024ULL * 1024ULL);
    ~MemoryPool();

    void* allocate(size_t bytes, cudaStream_t stream = 0);
    void deallocate(void* ptr);
    void defragment();
    void reset();
    Stats stats() const;

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

private:
    struct Block {
        size_t offset = 0;
        size_t size = 0;
        bool free = true;
    };

    static size_t align_up(size_t value, size_t alignment);
    static size_t next_power_of_two(size_t value);
    void rebuild_free_lists();
    void coalesce_around(std::list<Block>::iterator it);

    void* base_ptr_ = nullptr;
    size_t capacity_ = 0;
    mutable std::mutex mu_;
    std::list<Block> blocks_;
    std::map<size_t, std::list<std::list<Block>::iterator>> free_lists_;
    std::unordered_map<void*, std::list<Block>::iterator> allocated_;
    Stats stats_;
};

}  // namespace tensorfleet
