#include "tensorfleet/memory_pool.h"

#include <algorithm>
#include <stdexcept>

#include "tensorfleet/cuda_check.h"

namespace tensorfleet {

MemoryPool::MemoryPool(size_t initial_size_bytes) : capacity_(initial_size_bytes) {
    if (capacity_ == 0) {
        throw std::invalid_argument("MemoryPool capacity must be > 0");
    }
    CUDA_CHECK(cudaMalloc(&base_ptr_, capacity_));
    blocks_.push_back(Block{0, capacity_, true});
    free_lists_[next_power_of_two(capacity_)].push_back(blocks_.begin());
    stats_.total_allocated = capacity_;
}

MemoryPool::~MemoryPool() {
    if (base_ptr_ != nullptr) {
        cudaFree(base_ptr_);
    }
}

size_t MemoryPool::align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

size_t MemoryPool::next_power_of_two(size_t value) {
    if (value <= 1) {
        return 1;
    }
    value--;
    for (size_t i = 1; i < sizeof(size_t) * 8; i <<= 1) {
        value |= value >> i;
    }
    return value + 1;
}

void MemoryPool::rebuild_free_lists() {
    free_lists_.clear();
    for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
        if (it->free && it->size > 0) {
            free_lists_[next_power_of_two(it->size)].push_back(it);
        }
    }
}

void* MemoryPool::allocate(size_t bytes, cudaStream_t) {
    std::lock_guard<std::mutex> lock(mu_);
    const size_t request = align_up(bytes, 256);
    if (request == 0 || request > capacity_) {
        throw std::bad_alloc();
    }

    const size_t min_bucket = next_power_of_two(request);
    for (auto bucket_it = free_lists_.lower_bound(min_bucket); bucket_it != free_lists_.end(); ++bucket_it) {
        auto& bucket = bucket_it->second;
        while (!bucket.empty()) {
            auto block_it = bucket.front();
            bucket.pop_front();
            if (block_it == blocks_.end() || !block_it->free || block_it->size < request) {
                continue;
            }

            const size_t remaining = block_it->size - request;
            block_it->free = false;
            block_it->size = request;

            if (remaining > 0) {
                Block tail{block_it->offset + request, remaining, true};
                auto inserted = blocks_.insert(std::next(block_it), tail);
                free_lists_[next_power_of_two(inserted->size)].push_back(inserted);
            }

            void* ptr = static_cast<char*>(base_ptr_) + block_it->offset;
            allocated_[ptr] = block_it;
            stats_.current_usage += request;
            stats_.peak_usage = std::max(stats_.peak_usage, stats_.current_usage);
            stats_.num_allocations++;
            rebuild_free_lists();
            return ptr;
        }
    }

    throw std::bad_alloc();
}

void MemoryPool::deallocate(void* ptr) {
    if (ptr == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    const auto found = allocated_.find(ptr);
    if (found == allocated_.end()) {
        return;
    }

    auto block_it = found->second;
    allocated_.erase(found);
    block_it->free = true;
    stats_.current_usage -= block_it->size;
    coalesce_around(block_it);
    rebuild_free_lists();
}

void MemoryPool::coalesce_around(std::list<Block>::iterator it) {
    if (it != blocks_.begin()) {
        auto prev = std::prev(it);
        if (prev->free) {
            prev->size += it->size;
            it = blocks_.erase(it);
            it = prev;
        }
    }

    auto next = std::next(it);
    if (next != blocks_.end() && next->free) {
        it->size += next->size;
        blocks_.erase(next);
    }

}

void MemoryPool::defragment() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = blocks_.begin(); it != blocks_.end();) {
        auto next = std::next(it);
        if (next != blocks_.end() && it->free && next->free) {
            it->size += next->size;
            blocks_.erase(next);
        } else {
            ++it;
        }
    }
    rebuild_free_lists();
}

void MemoryPool::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    allocated_.clear();
    free_lists_.clear();
    blocks_.clear();
    blocks_.push_back(Block{0, capacity_, true});
    rebuild_free_lists();
    stats_.current_usage = 0;
}

MemoryPool::Stats MemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    Stats out = stats_;
    size_t free_bytes = 0;
    size_t largest_free = 0;
    for (const auto& block : blocks_) {
        if (block.free) {
            free_bytes += block.size;
            largest_free = std::max(largest_free, block.size);
        }
    }
    if (free_bytes > 0) {
        out.fragmentation_ratio = 1.0 - (static_cast<double>(largest_free) / static_cast<double>(free_bytes));
    }
    return out;
}

}  // namespace tensorfleet
