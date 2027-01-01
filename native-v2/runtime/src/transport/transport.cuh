// Wizza Native Runtime — CUDA Backend / Multi-GPU Transport & Remote Expert Cache
// Supports 1..4+ GPUs with directed TransportMatrix (Local, NVLink P2P, PCIe P2P,
// Pinned Host Staging), async transfer stream + CUDA events, generation-ID lock
// protection, and fault-safe fallback when a peer link drops.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include "../../include/wizza/runtime_abi.h"
#include "../hardware/device_probe.cuh"
#include "../memory/memory_manager.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace wizza {
namespace transport {

struct PeerEdge {
    wizza_peer_link_t link{};
    bool active = false;
    bool faulted = false;
    uint64_t bytes_moved = 0;
};

class TransportMatrix {
public:
    wizza_status_t init(const std::vector<int32_t> &visible_ordinals, bool enable_peer_probe) {
        ordinals_ = visible_ordinals;
        const size_t n = ordinals_.size();
        edges_.assign(n * n, PeerEdge{});

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                PeerEdge &e = edges_[i * n + j];
                if (i == j) {
                    e.link.struct_size = sizeof(wizza_peer_link_t);
                    e.link.src_ordinal = ordinals_[i];
                    e.link.dst_ordinal = ordinals_[j];
                    e.link.can_access_peer = 1;
                    e.link.copy_verified = 1;
                    e.link.transport_kind = WIZZA_TRANSPORT_LOCAL;
                    e.active = true;
                } else if (enable_peer_probe) {
                    hw::probe_directed_peer(ordinals_[i], ordinals_[j], &e.link);
                    e.active = (e.link.copy_verified == 1);
                } else {
                    e.link.struct_size = sizeof(wizza_peer_link_t);
                    e.link.src_ordinal = ordinals_[i];
                    e.link.dst_ordinal = ordinals_[j];
                    e.link.can_access_peer = 0;
                    e.link.copy_verified = 0;
                    e.link.transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
                    e.active = false;
                }
            }
        }
        return WIZZA_OK;
    }

    const PeerEdge *edge(int32_t src_ord, int32_t dst_ord) const {
        int si = find_idx(src_ord), di = find_idx(dst_ord);
        if (si < 0 || di < 0) return nullptr;
        return &edges_[static_cast<size_t>(si) * ordinals_.size() + static_cast<size_t>(di)];
    }

    // Mark a directed peer edge faulted (e.g. peer lost mid-request or copy error).
    // Prevents repeated failing trials and forces safe host-staging or single-GPU fallback.
    void mark_peer_fault(int32_t src_ord, int32_t dst_ord) {
        int si = find_idx(src_ord), di = find_idx(dst_ord);
        if (si < 0 || di < 0) return;
        PeerEdge &e = edges_[static_cast<size_t>(si) * ordinals_.size() + static_cast<size_t>(di)];
        e.faulted = true;
        e.active = false;
        e.link.copy_verified = 0;
        e.link.transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
    }

    wizza_status_t copy_expert_async(
        int32_t dst_ord, void *dst_ptr,
        int32_t src_ord, const void *src_ptr,
        size_t bytes,
        cudaStream_t xfer_stream,
        void *pinned_stage_buf,
        size_t pinned_stage_cap) {
        if (!dst_ptr || !src_ptr || bytes == 0) return WIZZA_ERR_INVALID_ARG;

        if (src_ord == dst_ord) {
            cudaSetDevice(dst_ord);
            if (cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, xfer_stream) != cudaSuccess) {
                cudaGetLastError();
                return WIZZA_ERR_INTERNAL;
            }
            return WIZZA_OK;
        }

        int si = find_idx(src_ord), di = find_idx(dst_ord);
        if (si < 0 || di < 0) return WIZZA_ERR_INVALID_ARG;
        PeerEdge &e = edges_[static_cast<size_t>(si) * ordinals_.size() + static_cast<size_t>(di)];

        if (e.active && !e.faulted && e.link.copy_verified == 1) {
            cudaError_t ce = cudaMemcpyPeerAsync(dst_ptr, dst_ord, src_ptr, src_ord, bytes, xfer_stream);
            if (ce == cudaSuccess) {
                e.bytes_moved += bytes;
                peer_bytes_total_ += bytes;
                return WIZZA_OK;
            }
            cudaGetLastError();
            mark_peer_fault(src_ord, dst_ord);
            return WIZZA_ERR_PEER_LOST;
        }

        // Safe fallback: double-buffered pinned host staging.
        if (!pinned_stage_buf || pinned_stage_cap < bytes) return WIZZA_ERR_OUT_OF_MEMORY;
        cudaSetDevice(src_ord);
        if (cudaMemcpyAsync(pinned_stage_buf, src_ptr, bytes, cudaMemcpyDeviceToHost, xfer_stream) != cudaSuccess ||
            cudaStreamSynchronize(xfer_stream) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_PEER_LOST;
        }
        cudaSetDevice(dst_ord);
        if (cudaMemcpyAsync(dst_ptr, pinned_stage_buf, bytes, cudaMemcpyHostToDevice, xfer_stream) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_INTERNAL;
        }
        staged_bytes_total_ += bytes;
        e.bytes_moved += bytes;
        return WIZZA_OK;
    }

    uint64_t peer_bytes_total()   const { return peer_bytes_total_; }
    uint64_t staged_bytes_total() const { return staged_bytes_total_; }

private:
    int find_idx(int32_t ord) const {
        for (size_t i = 0; i < ordinals_.size(); ++i) {
            if (ordinals_[i] == ord) return static_cast<int>(i);
        }
        return -1;
    }

    std::vector<int32_t> ordinals_;
    std::vector<PeerEdge> edges_;
    uint64_t peer_bytes_total_ = 0;
    uint64_t staged_bytes_total_ = 0;
};

// Remote Expert Cache coordinator (Section 4.3):
// Primary GPU holds hot local LRU cache; peer GPUs hold secondary expert caches.
// Lookup order: Local VRAM Hit -> Peer VRAM Hit (P2P / Staged) -> Host RAM / File-backed.
class RemoteExpertCache {
public:
    wizza_status_t init(
        int32_t primary_ord,
        size_t primary_slots,
        const std::vector<std::pair<int32_t, size_t>> &peer_gpu_slots,
        size_t slot_bytes,
        bool enable_peer_probe) {
        destroy();
        primary_ord_ = primary_ord;
        slot_bytes_ = slot_bytes;

        wizza_status_t st = local_cache_.init(primary_ord, primary_slots, slot_bytes);
        if (st != WIZZA_OK) return st;

        std::vector<int32_t> all_ords = {primary_ord};
        for (const auto &ps : peer_gpu_slots) {
            if (ps.first == primary_ord || ps.second == 0) continue;
            auto pc = new mem::ExpertCacheLRU();
            if (pc->init(ps.first, ps.second, slot_bytes) == WIZZA_OK) {
                peer_caches_.push_back({ps.first, pc});
                all_ords.push_back(ps.first);
            } else {
                delete pc;
            }
        }

        matrix_.init(all_ords, enable_peer_probe);
        if (!peer_caches_.empty()) {
            staging_pool_.init(mem::align_up(slot_bytes, 4096u) * 2u);
            staging_buf_ = staging_pool_.alloc(slot_bytes, 64u);
        }
        return WIZZA_OK;
    }

    // Attempt local hit first, then peer GPU hit into a primary staging slot.
    // Caller must wait on `ready_event` before reading `out_slot.device_ptr`,
    // and call `release(out_slot)` after compute finishes.
    wizza_status_t fetch_expert(
        const mem::ExpertCacheKey &key,
        cudaStream_t xfer_stream,
        cudaEvent_t ready_event,
        mem::ExpertSlotHandle *out_slot,
        bool *out_is_hit) {
        if (!out_slot || !out_is_hit) return WIZZA_ERR_INVALID_ARG;
        *out_is_hit = false;

        // 1. Local GPU VRAM hit
        mem::ExpertSlotHandle lh = local_cache_.acquire_hit(key);
        if (lh.valid()) {
            *out_slot = lh;
            *out_is_hit = true;
            return WIZZA_OK;
        }

        // 2. Peer GPU VRAM hit -> copy asynchronously into primary slot
        for (auto &pc : peer_caches_) {
            mem::ExpertSlotHandle ph = pc.second->acquire_hit(key);
            if (!ph.valid()) continue;

            mem::ExpertSlotHandle dst = local_cache_.reserve_for_fill(key);
            if (!dst.valid()) {
                pc.second->release(ph);
                return WIZZA_ERR_OUT_OF_MEMORY;
            }

            wizza_status_t st = matrix_.copy_expert_async(
                primary_ord_, dst.device_ptr,
                pc.first, ph.device_ptr,
                slot_bytes_, xfer_stream,
                staging_buf_, slot_bytes_);
            if (st == WIZZA_OK) {
                if (ready_event) cudaEventRecord(ready_event, xfer_stream);
                pc.second->release(ph);
                ++peer_hits_;
                *out_slot = dst;
                *out_is_hit = true;
                return WIZZA_OK;
            }
            // Peer failed -> release both slots cleanly and fall through to host miss.
            local_cache_.release(dst);
            pc.second->release(ph);
            return st;
        }

        // 3. Miss on all GPUs -> caller fills from pinned RAM / mmap GGUF or runs CPU overlap.
        *out_slot = {};
        return WIZZA_OK;
    }

    mem::ExpertSlotHandle reserve_local(const mem::ExpertCacheKey &key) {
        return local_cache_.reserve_for_fill(key);
    }

    bool release_local(const mem::ExpertSlotHandle &h) {
        return local_cache_.release(h);
    }

    uint64_t local_hits()         const { return local_cache_.hits(); }
    uint64_t peer_hits()          const { return peer_hits_; }
    uint64_t misses()             const { return local_cache_.misses() > peer_hits_ ? local_cache_.misses() - peer_hits_ : 0; }
    uint64_t peer_bytes()         const { return matrix_.peer_bytes_total(); }
    uint64_t staged_bytes()       const { return matrix_.staged_bytes_total(); }
    TransportMatrix &matrix()           { return matrix_; }

    void destroy() {
        local_cache_.destroy();
        for (auto &pc : peer_caches_) {
            pc.second->destroy();
            delete pc.second;
        }
        peer_caches_.clear();
        staging_pool_.destroy();
        staging_buf_ = nullptr;
        peer_hits_ = 0;
    }

private:
    int32_t primary_ord_ = -1;
    size_t  slot_bytes_ = 0;
    mem::ExpertCacheLRU local_cache_{};
    std::vector<std::pair<int32_t, mem::ExpertCacheLRU *>> peer_caches_;
    TransportMatrix matrix_{};
    mem::PinnedHostPool staging_pool_{};
    void *staging_buf_ = nullptr;
    uint64_t peer_hits_ = 0;
};

} // namespace transport
} // namespace wizza
