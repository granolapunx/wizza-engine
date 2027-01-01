// Wizza Native Runtime v4 — Chrono-Suffix N-Gram Speculative Drafter
// 100% Wizza clean-room implementation (zero weights, zero VRAM, microsecond proposals).
//
// Upgrades over v3 47-line SuffixIndex:
//   - 524,288-token (512K) history with O(1) generation-stamped reset (zero table memset stall!)
//   - 8-way Trigram + 4-way Bigram open-addressed tables with backward extension up to 32 tokens
//   - 32,768-token Cross-Turn Chrono-Suffix ring buffer (remembers code/JSON/names across turns!)
//   - `propose_after(extra, n_extra, max_k, out)` for Lookup Chaining after DFlash2 proposals!
//   - Works cleanly for BOTH Greedy and Sampled speculative verification!
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace wizza::spec {

class ChronoSuffix {
public:
    static constexpr int kTriWays = 8;
    static constexpr int kBiWays = 4;
    static constexpr size_t kChronoCap = 32768;

    explicit ChronoSuffix(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19)
        : min_match_(std::max(2, min_match)), max_match_(std::max(min_match_, max_match)) {
        size_t cap = 1024;
        while (cap < capacity_tokens) cap <<= 1;
        cap_tokens_ = cap;
        size_t tsize = std::min<size_t>(cap, 1u << 18); // 262K slots (~10 MB max, lazy-allocated on first use)
        tri_mask_ = tsize - 1;
        bi_mask_ = (tsize >> 1) - 1;
        chrono_mask_ = (kChronoCap * 2) - 1;
    }

    // Archive recent session tokens into the cross-turn Chrono ring, then O(1) reset current turn!
    void reset() {
        archive_to_chrono();
        hist_.clear();
        cool_ = 0;
        last_match_ = 0;
        ++gen_;
        if (gen_ == 0) {
            gen_ = 1;
            for (auto &s : tri_) s.gen = 0;
            for (auto &s : bi_) s.gen = 0;
        }
    }

    // Hard reset including cross-turn memory (for tests or fresh unrelated sessions)
    void reset_all() {
        hist_.clear();
        chrono_hist_.clear();
        cool_ = 0;
        last_match_ = 0;
        ++gen_;
        if (gen_ == 0) {
            gen_ = 1;
            for (auto &s : tri_) s.gen = 0;
            for (auto &s : bi_) s.gen = 0;
        }
        ++chrono_gen_;
        if (chrono_gen_ == 0) {
            chrono_gen_ = 1;
            for (auto &s : chrono_tri_) s.gen = 0;
        }
    }

    void append(int token) {
        ensure_tables();
        if (hist_.size() >= cap_tokens_) {
            // Keep the newest half in Chrono ring and roll forward cleanly
            archive_to_chrono();
            hist_.clear();
            ++gen_;
            if (gen_ == 0) {
                gen_ = 1;
                for (auto &s : tri_) s.gen = 0;
                for (auto &s : bi_) s.gen = 0;
            }
        }
        hist_.push_back(token);
        const size_t n = hist_.size();
        if (n >= 2) {
            insert_bi(bi_key(hist_[n - 2], hist_[n - 1]), static_cast<uint32_t>(n));
        }
        if (n >= 3) {
            insert_tri(tri_, tri_mask_, gen_, tri_key(hist_[n - 3], hist_[n - 2], hist_[n - 1]),
                       static_cast<uint32_t>(n));
        }
    }

    void append(const int *tokens, size_t count) {
        if (!tokens || count == 0) return;
        hist_.reserve(std::min(cap_tokens_, hist_.size() + count));
        for (size_t i = 0; i < count; ++i) append(tokens[i]);
    }

    // Propose up to `max_k` continuation tokens from current history (or cross-turn Chrono ring).
    int propose(int max_k, int *out) {
        return propose_impl(nullptr, 0, max_k, out);
    }

    // Lookup-Chain: propose up to `max_k` continuation tokens AFTER `extra[0..n_extra-1]`
    // (e.g., chain n-gram lookup directly onto the end of a DFlash2 draft block!).
    int propose_after(const int *extra, int n_extra, int max_k, int *out) {
        return propose_impl(extra, n_extra, max_k, out);
    }

    void observe(int matched, int proposed) {
        if (proposed <= 0) return;
        if (matched == 0) {
            cool_ = std::min(16, cool_ + 6);
        } else if (matched + 1 < proposed) {
            cool_ = std::min(8, cool_ + 2);
        } else {
            cool_ = 0;
        }
    }

    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }

private:
    struct TriSlot {
        uint64_t key = 0;
        uint32_t pos[kTriWays] = {};
        uint8_t count = 0;
        uint16_t gen = 0;
    };
    struct BiSlot {
        uint64_t key = 0;
        uint32_t pos[kBiWays] = {};
        uint8_t count = 0;
        uint16_t gen = 0;
    };

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    static inline uint64_t tri_key(int a, int b, int c) {
        uint64_t h = mix64(uint64_t(uint32_t(a)) * 0x9e3779b97f4a7c15ull ^
                           (uint64_t(uint32_t(b)) << 21) ^ uint64_t(uint32_t(c)));
        return h ? h : 1ull;
    }

    static inline uint64_t bi_key(int a, int b) {
        uint64_t h = mix64((uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b)));
        return h ? h : 1ull;
    }

    void ensure_tables() {
        if (tri_.empty()) {
            tri_.resize(tri_mask_ + 1);
            bi_.resize(bi_mask_ + 1);
        }
    }

    void ensure_chrono() {
        if (chrono_tri_.empty()) {
            chrono_tri_.resize(chrono_mask_ + 1);
        }
    }

    static void insert_tri(std::vector<TriSlot> &tbl, size_t mask, uint16_t gen,
                           uint64_t key, uint32_t end_pos) {
        size_t idx = size_t(key) & mask;
        for (size_t probe = 0; probe < 16; ++probe) {
            TriSlot &s = tbl[(idx + probe) & mask];
            if (s.gen != gen) {
                s.key = key;
                s.pos[0] = end_pos;
                s.count = 1;
                s.gen = gen;
                return;
            }
            if (s.key == key) {
                int shift = std::min<int>(s.count, kTriWays - 1);
                for (int k = shift; k > 0; --k) s.pos[k] = s.pos[k - 1];
                s.pos[0] = end_pos;
                if (s.count < kTriWays) ++s.count;
                return;
            }
        }
        // Evict home slot on dense probe collision
        TriSlot &s = tbl[idx];
        s.key = key;
        s.pos[0] = end_pos;
        s.count = 1;
        s.gen = gen;
    }

    void insert_bi(uint64_t key, uint32_t end_pos) {
        size_t idx = size_t(key) & bi_mask_;
        for (size_t probe = 0; probe < 8; ++probe) {
            BiSlot &s = bi_[(idx + probe) & bi_mask_];
            if (s.gen != gen_) {
                s.key = key;
                s.pos[0] = end_pos;
                s.count = 1;
                s.gen = gen_;
                return;
            }
            if (s.key == key) {
                int shift = std::min<int>(s.count, kBiWays - 1);
                for (int k = shift; k > 0; --k) s.pos[k] = s.pos[k - 1];
                s.pos[0] = end_pos;
                if (s.count < kBiWays) ++s.count;
                return;
            }
        }
        BiSlot &s = bi_[idx];
        s.key = key;
        s.pos[0] = end_pos;
        s.count = 1;
        s.gen = gen_;
    }

    static const TriSlot *find_tri(const std::vector<TriSlot> &tbl, size_t mask, uint16_t gen, uint64_t key) {
        if (tbl.empty()) return nullptr;
        size_t idx = size_t(key) & mask;
        for (size_t probe = 0; probe < 16; ++probe) {
            const TriSlot &s = tbl[(idx + probe) & mask];
            if (s.gen != gen) return nullptr;
            if (s.key == key) return &s;
        }
        return nullptr;
    }

    const BiSlot *find_bi(uint64_t key) const {
        if (bi_.empty()) return nullptr;
        size_t idx = size_t(key) & bi_mask_;
        for (size_t probe = 0; probe < 8; ++probe) {
            const BiSlot &s = bi_[(idx + probe) & bi_mask_];
            if (s.gen != gen_) return nullptr;
            if (s.key == key) return &s;
        }
        return nullptr;
    }

    void archive_to_chrono() {
        if (hist_.size() < 4) return;
        ensure_chrono();
        const size_t take = std::min(hist_.size(), kChronoCap / 2);
        const size_t start = hist_.size() - take;
        if (chrono_hist_.size() + take > kChronoCap) {
            // Keep newest half and rebuild compact chrono index
            size_t keep = std::min(chrono_hist_.size(), kChronoCap / 2);
            if (keep > 0) {
                std::vector<int> kept(chrono_hist_.end() - keep, chrono_hist_.end());
                chrono_hist_.swap(kept);
            } else {
                chrono_hist_.clear();
            }
            ++chrono_gen_;
            if (chrono_gen_ == 0) {
                chrono_gen_ = 1;
                for (auto &s : chrono_tri_) s.gen = 0;
            }
            for (size_t i = 2; i < chrono_hist_.size(); ++i) {
                insert_tri(chrono_tri_, chrono_mask_, chrono_gen_,
                           tri_key(chrono_hist_[i - 2], chrono_hist_[i - 1], chrono_hist_[i]),
                           static_cast<uint32_t>(i + 1));
            }
        }
        for (size_t i = start; i < hist_.size(); ++i) {
            chrono_hist_.push_back(hist_[i]);
            size_t cn = chrono_hist_.size();
            if (cn >= 3) {
                insert_tri(chrono_tri_, chrono_mask_, chrono_gen_,
                           tri_key(chrono_hist_[cn - 3], chrono_hist_[cn - 2], chrono_hist_[cn - 1]),
                           static_cast<uint32_t>(cn));
            }
        }
    }

    int propose_impl(const int *extra, int n_extra, int max_k, int *out) {
        last_match_ = 0;
        if (cool_ > 0) {
            --cool_;
            return 0;
        }
        if (max_k <= 0 || !out) return 0;
        const size_t hlen = hist_.size();
        const size_t total = hlen + size_t(std::max(0, n_extra));
        if (total < size_t(min_match_)) return 0;

        auto tail_at = [&](size_t back) -> int {
            // back=0 is newest token (total - 1), back=1 is total - 2, ...
            size_t idx = total - 1 - back;
            return (idx < hlen) ? hist_[idx] : extra[idx - hlen];
        };

        int best_len = 0;
        uint32_t best_end = 0;
        bool best_in_chrono = false;

        // 1. Search current turn trigram table (8-way, most recent first!)
        if (total >= 3 && !tri_.empty()) {
            uint64_t k3 = tri_key(tail_at(2), tail_at(1), tail_at(0));
            if (const TriSlot *s = find_tri(tri_, tri_mask_, gen_, k3)) {
                for (uint8_t w = 0; w < s->count; ++w) {
                    uint32_t ep = s->pos[w];
                    // Must have at least 1 token strictly ahead of `ep` in `hist_` and not match self!
                    if (ep >= hlen || (n_extra == 0 && ep == hlen)) continue;
                    // Verify exact trigram match (eliminates hash collisions)
                    if (ep < 3 || hist_[ep - 1] != tail_at(0) || hist_[ep - 2] != tail_at(1) ||
                        hist_[ep - 3] != tail_at(2)) continue;
                    int mlen = 3;
                    int lim = std::min<int>(max_match_, int(std::min<size_t>(ep, total)));
                    while (mlen < lim && hist_[ep - 1 - mlen] == tail_at(mlen)) ++mlen;
                    if (mlen > best_len) {
                        best_len = mlen;
                        best_end = ep;
                        best_in_chrono = false;
                        if (best_len >= max_match_) break;
                    }
                }
            }
        }

        // 2. Fallback to cross-turn Chrono-Suffix trigram ring (require >= 4-token match for precision!)
        if (best_len < 4 && total >= 4 && !chrono_tri_.empty()) {
            uint64_t k3 = tri_key(tail_at(2), tail_at(1), tail_at(0));
            if (const TriSlot *s = find_tri(chrono_tri_, chrono_mask_, chrono_gen_, k3)) {
                const size_t clen = chrono_hist_.size();
                for (uint8_t w = 0; w < s->count; ++w) {
                    uint32_t ep = s->pos[w];
                    if (ep >= clen || ep < 4) continue;
                    if (chrono_hist_[ep - 1] != tail_at(0) || chrono_hist_[ep - 2] != tail_at(1) ||
                        chrono_hist_[ep - 3] != tail_at(2)) continue;
                    int mlen = 3;
                    int lim = std::min<int>(max_match_, int(std::min<size_t>(ep, total)));
                    while (mlen < lim && chrono_hist_[ep - 1 - mlen] == tail_at(mlen)) ++mlen;
                    if (mlen >= 4 && mlen > best_len) {
                        best_len = mlen;
                        best_end = ep;
                        best_in_chrono = true;
                        if (best_len >= max_match_) break;
                    }
                }
            }
        }

        // 3. Bigram fallback when min_match_ == 2
        if (best_len < min_match_ && min_match_ <= 2 && total >= 2 && !bi_.empty()) {
            uint64_t k2 = bi_key(tail_at(1), tail_at(0));
            if (const BiSlot *s = find_bi(k2)) {
                for (uint8_t w = 0; w < s->count; ++w) {
                    uint32_t ep = s->pos[w];
                    if (ep >= hlen || ep < 2) continue;
                    if (hist_[ep - 1] != tail_at(0) || hist_[ep - 2] != tail_at(1)) continue;
                    best_len = 2;
                    best_end = ep;
                    best_in_chrono = false;
                    break;
                }
            }
        }

        if (best_len < min_match_) return 0;

        last_match_ = best_len;
        const auto &src = best_in_chrono ? chrono_hist_ : hist_;
        const size_t avail = src.size() - size_t(best_end);
        const int emit = static_cast<int>(std::min<size_t>(size_t(max_k), avail));
        for (int i = 0; i < emit; ++i) {
            out[i] = src[size_t(best_end) + size_t(i)];
        }
        return emit;
    }

    int min_match_ = 3;
    int max_match_ = 32;
    size_t cap_tokens_ = 1u << 19;
    size_t tri_mask_ = 0;
    size_t bi_mask_ = 0;
    size_t chrono_mask_ = 0;
    uint16_t gen_ = 1;
    uint16_t chrono_gen_ = 1;
    int cool_ = 0;
    int last_match_ = 0;
    std::vector<int> hist_;
    std::vector<TriSlot> tri_;
    std::vector<BiSlot> bi_;
    std::vector<int> chrono_hist_;
    std::vector<TriSlot> chrono_tri_;
};

} // namespace wizza::spec
