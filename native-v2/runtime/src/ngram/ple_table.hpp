// Wizza Native Runtime v4 — Canonical Hashed N-Gram PLE Table Engine
// 100% Wizza clean-room implementation.
//
// Features:
//   - Bit-exact 16-head hashed bigram+trigram PLE index calculation (`compute_rows`)
//     matching HuggingFace Qwen4Exp `_shift_right_ignore_eos` across all models.
//   - Dual transport:
//       * Direct Async Unbuffered SSD I/O (`PleReader`) + 1M-row clock cache + NVMe keepalive
//         (used automatically when PLE + experts exceed safe physical RAM — e.g. Flash Next 28.8 GB PLE!)
//       * Mmap + Hot Row Cache when physical RAM comfortably holds experts + PLE (e.g. Qwen4)
//   - Split `issue_batch()` / `collect_batch()` for latency hiding & wide prefill wave overlap!
//   - Supports ALL 31 GGML quant types via `quant::host_dequant_row`.
#pragma once

#include "../kernels/wizza_quants.cuh"
#include "../loader/gguf_loader.cuh"
#include "ple_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace wizza::ngram {

struct PleTableConfig {
    std::string shard_path;
    const uint8_t *mmap_base = nullptr; // optional: non-null only if shard stays mapped (Mmap mode)
    uint64_t abs_offset = 0;
    uint64_t n_rows = 0;
    int type_id = 0;
    int head_dim = 160;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t eos_id = 248044;
    std::vector<int64_t> multipliers;
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
};

class PleTable {
public:
    PleTable() = default;
    ~PleTable() { close(); }
    PleTable(const PleTable &) = delete;
    PleTable &operator=(const PleTable &) = delete;

    bool open(const PleTableConfig &cfg, bool prefer_direct, uint64_t cache_rows,
              uint32_t max_inflight, std::string &err) {
        close();
        cfg_ = cfg;
        total_heads_ = (cfg_.ngram_size - 1) * cfg_.heads_per_ngram;
        row_bytes_ = static_cast<uint32_t>(loader::row_bytes(cfg_.type_id, static_cast<uint64_t>(cfg_.head_dim)));
        if (total_heads_ <= 0 || row_bytes_ == 0 || cfg_.multipliers.size() < 3 ||
            static_cast<int>(cfg_.head_offsets.size()) < total_heads_ ||
            static_cast<int>(cfg_.head_vocab_sizes.size()) < total_heads_) {
            err = "Invalid PLE table metadata";
            return false;
        }
        use_direct_ = false;
        if (prefer_direct && !cfg_.shard_path.empty()) {
            if (reader_.open(cfg_.shard_path, cfg_.abs_offset, cfg_.n_rows, row_bytes_,
                             max_inflight, cache_rows, err, /*use_direct=*/true)) {
                use_direct_ = true;
                // Keep Windows 11 NVMe drives awake during active decode windows
                reader_.set_keepalive(180.0, 45.0);
            }
        }
        if (!use_direct_ && !cfg_.mmap_base) {
            // Fallback to buffered async PleReader if shard is not mapped
            if (!reader_.open(cfg_.shard_path, cfg_.abs_offset, cfg_.n_rows, row_bytes_,
                              max_inflight, cache_rows, err, /*use_direct=*/false)) {
                return false;
            }
            use_direct_ = true;
        }
        open_ = true;
        return true;
    }

    void close() {
        reader_.close();
        open_ = false;
        use_direct_ = false;
    }

    bool is_open() const { return open_; }
    bool is_direct() const { return use_direct_ && reader_.is_direct(); }
    int total_heads() const { return total_heads_; }
    int hidden_dim() const { return total_heads_ * cfg_.head_dim; }
    uint32_t row_bytes() const { return row_bytes_; }
    PleReaderStats stats() const { return reader_.snapshot(); }

    // Compute exact hashed row indices for `M` consecutive tokens and update `hist[2]` in-place.
    void compute_rows(const int *tokens, int M, int64_t hist[2], uint32_t *out_rows) const {
        const uint64_t m0 = static_cast<uint64_t>(cfg_.multipliers[0]);
        const uint64_t m1 = static_cast<uint64_t>(cfg_.multipliers[1]);
        const uint64_t m2 = static_cast<uint64_t>(cfg_.multipliers[2]);
        for (int m = 0; m < M; ++m) {
            int64_t tok = tokens[m];
            int64_t w0 = tok;
            int64_t w1 = (hist[1] == cfg_.eos_id) ? cfg_.eos_id : hist[1];
            int64_t w2 = (hist[1] == cfg_.eos_id || hist[0] == cfg_.eos_id) ? cfg_.eos_id : hist[0];
            hist[0] = hist[1];
            hist[1] = tok;

            const uint64_t mix2 = (static_cast<uint64_t>(w0) * m0) ^ (static_cast<uint64_t>(w1) * m1);
            const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(w2) * m2);

            uint32_t *dst = out_rows + size_t(m) * total_heads_;
            for (int h = 0; h < total_heads_; ++h) {
                uint64_t key = (h < cfg_.heads_per_ngram) ? mix2 : mix3;
                uint64_t vsz = static_cast<uint64_t>(cfg_.head_vocab_sizes[h]);
                uint64_t off = static_cast<uint64_t>(cfg_.head_offsets[h]);
                dst[h] = static_cast<uint32_t>((key % vsz) + off);
            }
        }
    }

    // Split async batch gather handle (supports both decode M=1..8 and wide prefill M=1..24576!)
    struct BatchTicket {
        PleReader::Ticket io_ticket{};
        int M = 0;
        std::vector<uint32_t> rows;
        std::vector<uint8_t> raw;
    };

    void issue_batch(const int *tokens, int M, int64_t hist[2], BatchTicket &bt) {
        bt.M = M;
        if (!open_ || M <= 0) return;
        const size_t total = size_t(M) * total_heads_;
        bt.rows.resize(total);
        compute_rows(tokens, M, hist, bt.rows.data());
        if (use_direct_) {
            bt.raw.resize(total * row_bytes_);
            bt.io_ticket = reader_.issue(bt.rows.data(), total, bt.raw.data());
        } else {
            bt.io_ticket = PleReader::Ticket{0};
        }
    }

    bool collect_batch(BatchTicket &bt, float *out_emb, std::string &err) {
        if (!open_ || bt.M <= 0) return true;
        const size_t total = size_t(bt.M) * total_heads_;
        if (use_direct_) {
            if (!reader_.collect(bt.io_ticket, err)) return false;
            for (size_t i = 0; i < total; ++i) {
                quant::host_dequant_row(
                    cfg_.type_id, bt.raw.data() + i * row_bytes_,
                    out_emb + i * cfg_.head_dim, cfg_.head_dim);
            }
            return true;
        }
        // Mmap path: read directly from mapped file
        const uint8_t *base = cfg_.mmap_base + cfg_.abs_offset;
        for (size_t i = 0; i < total; ++i) {
            uint64_t row = bt.rows[i];
            if (row < cfg_.n_rows) {
                quant::host_dequant_row(
                    cfg_.type_id, base + row * row_bytes_,
                    out_emb + i * cfg_.head_dim, cfg_.head_dim);
            } else {
                std::memset(out_emb + i * cfg_.head_dim, 0, size_t(cfg_.head_dim) * sizeof(float));
            }
        }
        return true;
    }

    // Convenience synchronous gather for M tokens (uses Direct Async batching internally!)
    bool gather_batch(const int *tokens, int M, int64_t hist[2], float *out_emb, std::string &err) {
        BatchTicket bt;
        issue_batch(tokens, M, hist, bt);
        return collect_batch(bt, out_emb, err);
    }

    // Non-blocking prefetch for speculated draft tokens into row cache while GPU verifies!
    void prefetch_speculative(const int *tokens, int M, const int64_t hist_in[2]) {
        if (!open_ || !use_direct_ || M <= 0) return;
        int64_t hist[2] = {hist_in[0], hist_in[1]};
        std::vector<uint32_t> rows(size_t(M) * total_heads_);
        compute_rows(tokens, M, hist, rows.data());
        reader_.prefetch(rows.data(), rows.size());
    }

private:
    PleTableConfig cfg_{};
    PleReader reader_;
    bool open_ = false;
    bool use_direct_ = false;
    int total_heads_ = 0;
    uint32_t row_bytes_ = 0;
};

} // namespace wizza::ngram
