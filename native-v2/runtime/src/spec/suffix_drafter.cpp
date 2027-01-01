#include "wizza/spec/suffix_drafter.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <stdexcept>

namespace wizza::spec {
namespace {
constexpr size_t span = 24;
constexpr size_t archive = 32768;
uint32_t pair_id(uint32_t a, uint32_t b) {
    return std::rotl(a*2654435761u,13) ^ (b*2246822519u);
}
uint32_t triple_id(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = pair_id(a,b) + std::rotl(c*3266489917u,7);
    return x ^ (x >> 16);
}
bool option(const char* name, bool fallback) {
    const auto* v = std::getenv(name);
    return v ? *v != '0' : fallback;
}
}

void SuffixDrafter::Index::init(size_t capacity, bool bigrams, bool long_keys) {
    const size_t bins = std::bit_ceil(std::clamp<size_t>(capacity,256,1u<<20));
    heads.resize(bins);
    tokens.reserve(capacity);
    previous.reserve(capacity);
    if (bigrams) {
        pairs.resize(std::min<size_t>(bins,131072));
        pair_previous.reserve(capacity);
    }
    if (long_keys) anchors.resize(1u<<18);
}

void SuffixDrafter::Index::push(int32_t id) {
    const auto n = tokens.size();
    if (n >= UINT32_MAX) throw std::length_error("Wizza lookup history exhausted");
    const auto* h = tokens.data();
    // Store the position immediately after the key. Zero is the empty link.
    if (!anchors.empty() && n >= span)
        anchors[triple_id(h[n-span],h[n-11],h[n-1]) & (anchors.size()-1)] = uint32_t(n);
    auto link = [n](auto& table, auto& chain, uint32_t key, bool valid) {
        auto& head = table[key & (table.size()-1)];
        chain.push_back(valid ? head : 0);
        if (valid) head = uint32_t(n+1);
    };
    if (!pairs.empty()) {
        const bool ok = n && id >= 256 && h[n-1] >= 256;
        link(pairs,pair_previous,ok ? pair_id(h[n-1],id) : 0,ok);
    }
    link(heads,previous,n>=2 ? triple_id(h[n-2],h[n-1],id) : 0,n>=2);
    tokens.push_back(id);
}
void SuffixDrafter::Index::clear() {
    tokens.clear();
    previous.clear();
    pair_previous.clear();
    for (auto* bins : {&heads,&pairs,&anchors}) std::fill(bins->begin(),bins->end(),0);
}

SuffixDrafter::SuffixDrafter(int minimum,int maximum,size_t capacity)
    : low_(std::max(3,minimum)), high_(std::max(low_,maximum)),
      remember_(option("WIZZA_CHRONO_SUFFIX",true)) {
    live_.init(capacity,remember_,option("WIZZA_ANCHORS",false));
    if (remember_) prior_.init(archive,false,false);
}
void SuffixDrafter::reset() {
    if (remember_ && size()>=8) {
        const auto count = std::min(archive/2,size());
        if (prior_.tokens.size()+count > archive) {
            const auto& p = prior_.tokens;
            std::vector<int32_t> keep(p.end()-(archive-count),p.end());
            prior_.clear();
            for (auto id : keep) prior_.push(id);
        }
        for (size_t i=size()-count; i<size(); ++i) prior_.push(live_.tokens[i]);
    }
    live_.clear();
    matched_=0;
}
void SuffixDrafter::append(const int32_t* data, size_t count) {
    if (count && !data) throw std::invalid_argument("empty token buffer");
    for (size_t i=0; i<count; ++i) live_.push(data[i]);
}

int SuffixDrafter::propose_after(const int32_t* pending,int length,int limit,int32_t* output) {
    matched_=0;
    if (length<0 || (length && !pending) || !output || limit<=0) return 0;
    const size_t committed=size(), total=committed+length;
    if (total<4) return 0;
    auto at = [&](size_t i) { return i<committed ? live_.tokens[i] : pending[i-committed]; };
    auto copy = [&](const Index& src,size_t pos,int score,int cap) {
        const size_t end = &src==&live_ ? total : src.tokens.size();
        const int count = int(std::min<size_t>(end-pos,cap));
        for (int j=0; j<count; ++j) output[j] = &src==&live_ ? at(pos+j) : src.tokens[pos+j];
        matched_ = score;
        return count;
    };
    const int32_t last=at(total-1), prev=at(total-2);
    if (!live_.anchors.empty() && total>span && low_<=int(span) && high_>=int(span)) {
        const size_t end = live_.anchors[triple_id(at(total-span),at(total-11),last) & (live_.anchors.size()-1)];
        if (end>=span && end<total) {
            size_t i=1;
            while (i<=span && at(total-i)==at(end-i)) ++i;
            if (i>span) return copy(live_,end,int(span),limit);
        }
    }
    const auto key=triple_id(at(total-3),prev,last);
    auto search = [&](const Index& idx,int minimum,size_t end) {
        auto pos=idx.heads[key & (idx.heads.size()-1)];
        int best=0, seen=0;
        size_t winner=0;
        // Hashes are hints. Compare actual IDs, most recent first.
        for (int scan=0; scan<64 && pos && seen<WAYS; ++scan,pos=idx.previous[pos-1]) {
            const size_t bound=std::min({total,size_t(pos),size_t(high_)});
            size_t n=0;
            while (n<bound && idx.tokens[pos-1-n]==at(total-1-n)) ++n;
            if (n<3) continue;
            ++seen;
            if (pos<end && int(n)>best) {
                best=int(n);
                winner=pos;
                if (best==high_) break;
            }
        }
        return best>=minimum ? copy(idx,winner,best,limit) : 0;
    };
    if (auto n=search(live_,low_,total)) return n;
    if (!remember_) return 0;
    if (auto n=search(prior_,std::max(low_,4),prior_.tokens.size())) return n;
    if (prev<256 || last<256) return 0;
    auto pos=live_.pairs[pair_id(prev,last) & (live_.pairs.size()-1)];
    size_t winner=0;
    int seen=0;
    for (int scan=0; scan<64 && pos && seen<BI_WAYS; ++scan,pos=live_.pair_previous[pos-1]) {
        if (at(pos-2)!=prev || at(pos-1)!=last) continue;
        ++seen;
        if (pos>=total) continue;
        if (!winner) winner=pos;
        else if (at(winner)==at(pos)) return copy(live_,winner,low_,std::min(3,limit));
    }
    return 0;
}
}
