#pragma once
// Wizza Native Runtime Core v3 — Multi-Turn Conversation & Prefix Snapshot Cache
// 100% Wizza-owned clean-room C++17. Manages bounded-RAM prefix state snapshots across
// multi-turn conversations with LRU eviction, shared-prefix pinning, and exact token-ID match.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace wizza {
namespace core_v3 {

struct ConversationSnapshot {
    uint64_t id = 0;
    uint64_t last_used_tick = 0;
    bool pinned = false;              // shared system-prompt prefix stays pinned against eviction
    std::vector<int32_t> tokens;      // exact token sequence corresponding to this state
    std::vector<uint8_t> payload;     // serialized recurrent/KV/indexer/draft state bytes
    int32_t next_greedy_token = -1;
};

class ConversationCache {
public:
    explicit ConversationCache(size_t max_bytes = (2ULL << 30), size_t max_entries = 16)
        : max_bytes_(max_bytes), max_entries_(max_entries) {}

    void set_budget(size_t max_bytes, size_t max_entries = 16) {
        max_bytes_ = max_bytes;
        max_entries_ = max_entries;
        evict_to_budget(0);
    }

    // Find the snapshot whose ENTIRE token sequence is the longest strict prefix of `prompt`
    // (strict `< prompt.size()` so at least 1 tail token is evaluated to produce fresh logits).
    const ConversationSnapshot *find_longest_prefix(const int32_t *prompt, size_t prompt_len) {
        if (!prompt || prompt_len < 2) return nullptr;
        ConversationSnapshot *best = nullptr;
        size_t best_len = 0;
        for (auto &e : entries_) {
            const size_t n = e.tokens.size();
            if (n == 0 || n >= prompt_len || n <= best_len) continue;
            bool match = true;
            for (size_t i = 0; i < n; ++i) {
                if (e.tokens[i] != prompt[i]) { match = false; break; }
            }
            if (match) {
                best = &e;
                best_len = n;
            }
        }
        if (best) best->last_used_tick = ++tick_;
        return best;
    }

    uint64_t store(const int32_t *tokens, size_t n_tokens,
                   std::vector<uint8_t> &&payload,
                   int32_t next_greedy = -1, bool pinned = false) {
        if (!tokens || n_tokens == 0 || payload.empty()) return 0;
        if (payload.size() > max_bytes_) return 0;

        // Deduplicate identical token sequences (update in-place)
        for (auto &e : entries_) {
            if (e.tokens.size() == n_tokens &&
                std::equal(e.tokens.begin(), e.tokens.end(), tokens)) {
                total_bytes_ -= e.payload.size();
                e.payload = std::move(payload);
                total_bytes_ += e.payload.size();
                e.next_greedy_token = next_greedy;
                e.pinned = e.pinned || pinned;
                e.last_used_tick = ++tick_;
                return e.id;
            }
        }

        evict_to_budget(payload.size());
        if (entries_.size() >= max_entries_ || total_bytes_ + payload.size() > max_bytes_) {
            return 0; // pinned entries occupy entire budget
        }

        ConversationSnapshot snap;
        snap.id = ++next_id_;
        snap.last_used_tick = ++tick_;
        snap.pinned = pinned;
        snap.tokens.assign(tokens, tokens + n_tokens);
        snap.payload = std::move(payload);
        snap.next_greedy_token = next_greedy;
        total_bytes_ += snap.payload.size();
        entries_.push_back(std::move(snap));
        return entries_.back().id;
    }

    void clear() {
        entries_.clear();
        total_bytes_ = 0;
    }

    size_t entry_count() const { return entries_.size(); }
    size_t used_bytes()  const { return total_bytes_; }
    size_t max_bytes()   const { return max_bytes_; }

private:
    void evict_to_budget(size_t incoming_bytes) {
        while ((!entries_.empty()) &&
               (entries_.size() >= max_entries_ || total_bytes_ + incoming_bytes > max_bytes_)) {
            size_t victim = entries_.size();
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!entries_[i].pinned && entries_[i].last_used_tick < oldest) {
                    oldest = entries_[i].last_used_tick;
                    victim = i;
                }
            }
            if (victim == entries_.size()) break; // only pinned entries left
            total_bytes_ -= entries_[victim].payload.size();
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
        }
    }

    size_t max_bytes_ = 0;
    size_t max_entries_ = 16;
    size_t total_bytes_ = 0;
    uint64_t tick_ = 0;
    uint64_t next_id_ = 0;
    std::vector<ConversationSnapshot> entries_;
};

// Core v5 RadixPrefixCache: O(prompt_len) multi-branch Radix Prefix Tree + atomic disk persistence
// (`WZCS` magic + FNV-1a checksum) for branching multi-turn agents & shared system prompts.
class RadixPrefixCache {
public:
    explicit RadixPrefixCache(size_t max_bytes = (2ULL << 30), size_t max_entries = 64)
        : max_bytes_(max_bytes), max_entries_(max_entries) {
        nodes_.push_back(Node{});
    }

    uint64_t store(const int32_t *tokens, size_t n_tokens,
                   std::vector<uint8_t> &&payload,
                   int32_t next_greedy = -1, bool pinned = false) {
        if (!tokens || n_tokens == 0 || payload.empty() || payload.size() > max_bytes_) return 0;
        int cur = 0;
        for (size_t i = 0; i < n_tokens; ++i) {
            auto it = nodes_[cur].children.find(tokens[i]);
            if (it == nodes_[cur].children.end()) {
                int nxt = int(nodes_.size());
                nodes_[cur].children.emplace(tokens[i], nxt);
                Node child;
                child.parent = cur;
                child.edge_token = tokens[i];
                child.depth = nodes_[cur].depth + 1;
                nodes_.push_back(std::move(child));
                cur = nxt;
            } else {
                cur = it->second;
            }
        }
        if (nodes_[cur].has_snap) {
            total_bytes_ -= nodes_[cur].snap.payload.size();
            nodes_[cur].snap.payload = std::move(payload);
            total_bytes_ += nodes_[cur].snap.payload.size();
            nodes_[cur].snap.next_greedy_token = next_greedy;
            nodes_[cur].snap.pinned = nodes_[cur].snap.pinned || pinned;
            nodes_[cur].snap.last_used_tick = ++tick_;
            return nodes_[cur].snap.id;
        }
        evict_to_budget(payload.size());
        if (active_entries_ >= max_entries_ || total_bytes_ + payload.size() > max_bytes_) return 0;

        ConversationSnapshot snap;
        snap.id = ++next_id_;
        snap.last_used_tick = ++tick_;
        snap.pinned = pinned;
        snap.tokens.assign(tokens, tokens + n_tokens);
        snap.payload = std::move(payload);
        snap.next_greedy_token = next_greedy;
        total_bytes_ += snap.payload.size();
        nodes_[cur].snap = std::move(snap);
        nodes_[cur].has_snap = true;
        ++active_entries_;
        return nodes_[cur].snap.id;
    }

    // O(prompt_len) longest strict prefix match across all cached conversation branches!
    const ConversationSnapshot *find_longest_prefix(const int32_t *prompt, size_t prompt_len) {
        if (!prompt || prompt_len < 2) return nullptr;
        int cur = 0;
        int best_node = -1;
        // Strict prefix: walk at most prompt_len - 1 tokens.
        for (size_t i = 0; i + 1 < prompt_len; ++i) {
            auto it = nodes_[cur].children.find(prompt[i]);
            if (it == nodes_[cur].children.end()) break;
            cur = it->second;
            if (nodes_[cur].has_snap) best_node = cur;
        }
        if (best_node < 0) return nullptr;
        nodes_[best_node].snap.last_used_tick = ++tick_;
        return &nodes_[best_node].snap;
    }

    // Atomic disk persistence (`WZCS` magic + version + FNV-1a integrity hash).
    static uint64_t fnv1a_64(const void *data, size_t len, uint64_t h = 14695981039346656037ULL) {
        const auto *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        return h;
    }

    bool save_snapshot_file(const std::string &path, const ConversationSnapshot &snap) const {
        if (path.empty() || snap.tokens.empty() || snap.payload.empty()) return false;
        const std::string tmp = path + ".tmp";
        FILE *f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint64_t h = fnv1a_64(snap.tokens.data(), snap.tokens.size() * sizeof(int32_t));
        h = fnv1a_64(snap.payload.data(), snap.payload.size(), h);
        struct Header {
            uint32_t magic;
            uint32_t version;
            int32_t next_greedy;
            uint32_t flags;
            uint64_t n_tokens;
            uint64_t n_payload;
            uint64_t checksum;
        } hdr{0x53435A57u, 1u, snap.next_greedy_token, snap.pinned ? 1u : 0u,
              uint64_t(snap.tokens.size()), uint64_t(snap.payload.size()), h};
        bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
                  std::fwrite(snap.tokens.data(), sizeof(int32_t), snap.tokens.size(), f) == snap.tokens.size() &&
                  std::fwrite(snap.payload.data(), 1, snap.payload.size(), f) == snap.payload.size();
        std::fclose(f);
        if (!ok) { std::remove(tmp.c_str()); return false; }
        std::remove(path.c_str());
        if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
        return true;
    }

    uint64_t load_snapshot_file(const std::string &path) {
        if (path.empty()) return 0;
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) return 0;
        struct Header {
            uint32_t magic;
            uint32_t version;
            int32_t next_greedy;
            uint32_t flags;
            uint64_t n_tokens;
            uint64_t n_payload;
            uint64_t checksum;
        } hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x53435A57u || hdr.version != 1u ||
            hdr.n_tokens == 0 || hdr.n_payload == 0 || hdr.n_payload > max_bytes_) {
            std::fclose(f);
            return 0;
        }
        std::vector<int32_t> toks(size_t(hdr.n_tokens));
        std::vector<uint8_t> pay(size_t(hdr.n_payload));
        bool ok = std::fread(toks.data(), sizeof(int32_t), toks.size(), f) == toks.size() &&
                  std::fread(pay.data(), 1, pay.size(), f) == pay.size();
        std::fclose(f);
        if (!ok) return 0;
        uint64_t h = fnv1a_64(toks.data(), toks.size() * sizeof(int32_t));
        h = fnv1a_64(pay.data(), pay.size(), h);
        if (h != hdr.checksum) return 0;
        return store(toks.data(), toks.size(), std::move(pay), hdr.next_greedy, (hdr.flags & 1u) != 0);
    }

    size_t entry_count() const { return active_entries_; }
    size_t used_bytes()  const { return total_bytes_; }

private:
    struct Node {
        int parent = -1;
        int32_t edge_token = 0;
        size_t depth = 0;
        bool has_snap = false;
        ConversationSnapshot snap;
        std::unordered_map<int32_t, int> children;
    };

    void evict_to_budget(size_t incoming_bytes) {
        while (active_entries_ > 0 &&
               (active_entries_ >= max_entries_ || total_bytes_ + incoming_bytes > max_bytes_)) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < int(nodes_.size()); ++i) {
                if (nodes_[i].has_snap && !nodes_[i].snap.pinned && nodes_[i].snap.last_used_tick < oldest) {
                    oldest = nodes_[i].snap.last_used_tick;
                    victim = i;
                }
            }
            if (victim < 0) break;
            total_bytes_ -= nodes_[victim].snap.payload.size();
            nodes_[victim].snap = ConversationSnapshot{};
            nodes_[victim].has_snap = false;
            --active_entries_;
        }
    }

    size_t max_bytes_ = 0;
    size_t max_entries_ = 64;
    size_t total_bytes_ = 0;
    size_t active_entries_ = 0;
    uint64_t tick_ = 0;
    uint64_t next_id_ = 0;
    std::vector<Node> nodes_;
};

} // namespace core_v3
} // namespace wizza
