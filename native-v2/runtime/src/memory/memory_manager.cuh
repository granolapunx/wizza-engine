// Wizza Native Runtime — Core / Memory Manager & Inference / Expert & KV Cache
// Per-GPU byte-exact ArenaAllocator, PinnedHostPool, ExpertCacheLRU with
// (model_fp, layer, expert, proj, quant, layout_ver, offset) keys,
// verification-batch ref-count slot locking, and generation-ID anti-ABA protection.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include "../../include/wizza/runtime_abi.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <vector>

namespace wizza {
namespace mem {

static constexpr size_t kAlign256 = 256u;

static inline size_t align_up(size_t n, size_t a = kAlign256) {
    return (n + a - 1u) & ~(a - 1u);
}

// Byte-exact bump arena bound to a single CUDA device ordinal.
// Never pools VRAM across distinct GPUs into one flat address space.
struct DeviceArena {
    int32_t  device_ordinal = -1;
    uint8_t *base = nullptr;
    size_t   capacity = 0;
    size_t   used = 0;

    wizza_status_t init(int32_t ord, size_t bytes) {
        destroy();
        if (ord < 0 || bytes == 0) return WIZZA_ERR_INVALID_ARG;
        if (cudaSetDevice(ord) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_INVALID_ARG;
        }
        size_t cap = align_up(bytes);
        void *p = nullptr;
        if (cudaMalloc(&p, cap) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_OUT_OF_MEMORY;
        }
        device_ordinal = ord;
        base = static_cast<uint8_t *>(p);
        capacity = cap;
        used = 0;
        return WIZZA_OK;
    }

    void *alloc(size_t bytes, size_t align = kAlign256) {
        size_t off = align_up(used, align);
        if (!base || off + bytes > capacity) return nullptr;
        used = off + bytes;
        return base + off;
    }

    size_t remaining() const { return capacity > used ? capacity - used : 0u; }

    void reset() { used = 0; }

    void destroy() {
        if (base && device_ordinal >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device_ordinal);
            cudaFree(base);
            if (prev >= 0) cudaSetDevice(prev);
        }
        base = nullptr;
        capacity = 0;
        used = 0;
        device_ordinal = -1;
    }
};

// Bounded host pinned-memory pool (prevents OS paging/spill on low-RAM hosts).
struct PinnedHostPool {
    uint8_t *base = nullptr;
    size_t   capacity = 0;
    size_t   used = 0;

    wizza_status_t init(size_t bytes) {
        destroy();
        if (bytes == 0) return WIZZA_OK;
        size_t cap = align_up(bytes, 4096u);
        void *p = nullptr;
        if (cudaHostAlloc(&p, cap, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_OUT_OF_MEMORY;
        }
        base = static_cast<uint8_t *>(p);
        capacity = cap;
        used = 0;
        return WIZZA_OK;
    }

    void *alloc(size_t bytes, size_t align = 64u) {
        size_t off = align_up(used, align);
        if (!base || off + bytes > capacity) return nullptr;
        used = off + bytes;
        return base + off;
    }

    void reset() { used = 0; }

    void destroy() {
        if (base) cudaFreeHost(base);
        base = nullptr;
        capacity = 0;
        used = 0;
    }
};

// Per-GPU byte-exact budget calculator matching Handoff Section 5.
struct GpuMemoryBudget {
    int32_t  device_ordinal = 0;
    uint64_t free_after_init = 0;
    uint64_t safety_margin = 0;
    uint64_t unallocated_weights = 0;
    uint64_t kv_growth_reserve = 0;
    uint64_t recurrent_state = 0;
    uint64_t draft_buffers = 0;
    uint64_t graph_workspace = 0;
    uint64_t staging_bytes = 0;
    uint64_t transient_peak = 0;

    int64_t usable_bytes() const {
        return static_cast<int64_t>(free_after_init) - static_cast<int64_t>(safety_margin);
    }

    int64_t cache_room_bytes() const {
        uint64_t fixed = unallocated_weights + kv_growth_reserve + recurrent_state +
                         draft_buffers + graph_workspace + staging_bytes + transient_peak;
        return usable_bytes() - static_cast<int64_t>(fixed);
    }
};

// Strongly typed Expert Cache Key (Section 4.3):
// prevents cross-quant or cross-shard cache collisions.
struct ExpertCacheKey {
    uint64_t model_fingerprint = 0;
    uint64_t shard_offset = 0;
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    uint16_t projection_mask = 0; // bit0=gate, bit1=up, bit2=down
    uint16_t quant_type = 0;
    uint16_t layout_version = 1;
    uint16_t reserved = 0;

    bool operator==(const ExpertCacheKey &o) const {
        return model_fingerprint == o.model_fingerprint &&
               shard_offset == o.shard_offset &&
               layer_id == o.layer_id &&
               expert_id == o.expert_id &&
               projection_mask == o.projection_mask &&
               quant_type == o.quant_type &&
               layout_version == o.layout_version;
    }
};

struct ExpertCacheKeyHash {
    size_t operator()(const ExpertCacheKey &k) const noexcept {
        uint64_t h = k.model_fingerprint ^ (k.shard_offset * 0x9e3779b97f4a7c15ULL);
        h ^= (static_cast<uint64_t>(k.layer_id) << 32) | k.expert_id;
        h ^= (static_cast<uint64_t>(k.projection_mask) << 48) |
             (static_cast<uint64_t>(k.quant_type) << 16) | k.layout_version;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct ExpertSlotHandle {
    int32_t  slot_index = -1;
    uint64_t generation = 0;
    void    *device_ptr = nullptr;
    int32_t  device_ordinal = -1;
    bool     valid() const { return slot_index >= 0 && device_ptr != nullptr; }
};

// Fixed-slot LRU Expert Cache with:
//   - ref-count locking across verification batches (eviction NEVER touches locked slots)
//   - monotonic generation ID per slot (guards against ABA / stale pointer reads)
//   - strict device ownership (one cache instance per GPU)
class ExpertCacheLRU {
public:
    struct Slot {
        ExpertCacheKey key{};
        bool     occupied = false;
        uint32_t pin_count = 0;
        uint64_t generation = 0;
        int32_t prev = -1, next = -1;
        void    *ptr = nullptr;
    };

    wizza_status_t init(int32_t ord, size_t num_slots, size_t slot_bytes) {
        destroy();
        if (ord < 0 || num_slots == 0 || slot_bytes == 0) return WIZZA_ERR_INVALID_ARG;
        if (num_slots > INT32_MAX || slot_bytes > SIZE_MAX - kAlign256) return WIZZA_ERR_INVALID_ARG;
        slot_stride_ = align_up(slot_bytes, kAlign256);
        if (num_slots > (SIZE_MAX - kAlign256) / slot_stride_) return WIZZA_ERR_INVALID_ARG;
        wizza_status_t st = arena_.init(ord, slot_stride_ * num_slots);
        if (st != WIZZA_OK) return st;
        device_ordinal_ = ord;
        slots_.resize(num_slots);
        for (size_t i = 0; i < num_slots; ++i) {
            slots_[i].ptr = arena_.alloc(slot_stride_, kAlign256);
            slots_[i].generation = ++epoch_;
            append(static_cast<int32_t>(i));
        }
        index_.reserve(num_slots);
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
        return WIZZA_OK;
    }

    // Lookup and lock slot for active compute/verify batch.
    ExpertSlotHandle acquire_hit(const ExpertCacheKey &key) {
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return {};
        }
        Slot &s = slots_[it->second];
        if (!s.pin_count++) unlink_slot(it->second);
        ++hits_;
        return ExpertSlotHandle{it->second, s.generation, s.ptr, device_ordinal_};
    }

    // Allocate or evict an UNLOCKED slot and lock it with a fresh generation ID.
    // Returns invalid handle if all slots are currently pinned by an active batch.
    ExpertSlotHandle reserve_for_fill(const ExpertCacheKey &key) {
        auto existing = index_.find(key);
        if (existing != index_.end()) {
            Slot &s = slots_[existing->second];
            if (!s.pin_count++) unlink_slot(existing->second);
            return ExpertSlotHandle{existing->second, s.generation, s.ptr, device_ordinal_};
        }

        const int32_t victim = head_;
        if (victim < 0) return {};
        unlink_slot(victim);
        Slot &s = slots_[victim];
        if (s.occupied) {
            index_.erase(s.key);
            ++evictions_;
        }
        s.key = key;
        s.occupied = true;
        s.pin_count = 1;
        s.generation = ++epoch_;
        index_[key] = victim;
        return ExpertSlotHandle{victim, s.generation, s.ptr, device_ordinal_};
    }

    bool verify_generation(const ExpertSlotHandle &h) const {
        if (h.slot_index < 0 || static_cast<size_t>(h.slot_index) >= slots_.size()) return false;
        const Slot &s = slots_[h.slot_index];
        return h.device_ordinal == device_ordinal_ && s.occupied && s.generation == h.generation && s.ptr == h.device_ptr;
    }

    // Release slot lock after consumer stream event completes.
    bool release(const ExpertSlotHandle &h) {
        if (h.slot_index < 0 || static_cast<size_t>(h.slot_index) >= slots_.size()) return false;
        Slot &s = slots_[h.slot_index];
        if (!verify_generation(h) || s.pin_count == 0) return false;
        if (!--s.pin_count) append(h.slot_index);
        return true;
    }

    // Reclaim tail slots cleanly (e.g., if KV cache borrows tail memory) — waits until unpinned.
    bool is_all_unpinned() const {
        for (const auto &s : slots_) {
            if (s.pin_count > 0) return false;
        }
        return true;
    }

    bool clear() {
        if (!is_all_unpinned()) return false;
        head_ = tail_ = -1;
        index_.clear();
        for (auto &s : slots_) {
            s.occupied = false;
            s.pin_count = 0;
            s.generation = ++epoch_;
            append(static_cast<int32_t>(&s - slots_.data()));
        }
        return true;
    }

    void destroy() {
        index_.clear();
        slots_.clear();
        head_ = tail_ = -1;
        arena_.destroy();
        slot_stride_ = 0;
        device_ordinal_ = -1;
    }

    size_t   slot_count()  const { return slots_.size(); }
    size_t   slot_stride() const { return slot_stride_; }
    uint64_t hits()        const { return hits_; }
    uint64_t misses()      const { return misses_; }
    uint64_t evictions()   const { return evictions_; }

private:
    struct SlotCheckHelper {
        static bool matches(const void *a, const void *b) { return a == b; }
    };
    int32_t device_ordinal_ = -1;
    size_t  slot_stride_ = 0;
    DeviceArena arena_{};
    std::vector<Slot> slots_;
    std::unordered_map<ExpertCacheKey, int32_t, ExpertCacheKeyHash> index_;
    // Intrusive queue contains only unpinned slots. No allocation or
    // full-cache scan on a miss. The final release defines recency.
    uint64_t epoch_ = 0;
    int32_t head_ = -1, tail_ = -1;
    void unlink_slot(int32_t i) {
        Slot &s = slots_[i];
        if (s.prev < 0) head_ = s.next; else slots_[s.prev].next = s.next;
        if (s.next < 0) tail_ = s.prev; else slots_[s.next].prev = s.prev;
        s.prev = s.next = -1;
    }
    void append(int32_t i) {
        Slot &s = slots_[i];
        s.prev = tail_; s.next = -1;
        if (tail_ < 0) head_ = i; else slots_[tail_].next = i;
        tail_ = i;
    }
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace mem
} // namespace wizza
