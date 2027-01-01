#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>

namespace wizza::core {
// Windows display drivers and Linux compute deployments have different
// headroom requirements. Bytes enter here and MiB leave only at CLI boundaries.
struct RtxCapacity {
    uint64_t bytes;
    static constexpr uint64_t MiB = 1u<<20;
    static constexpr uint64_t GiB = 1u<<30;
    constexpr int display_floor() const noexcept {
        if (!bytes) return 0;
        const auto size=bytes/MiB;
        return size<5632 ? 448 : size<9728 ? 640 : size<15360 ? 960 : 1280;
    }
    constexpr int automatic_reserve() const noexcept {
        if (!bytes || bytes>12800*MiB) return 700;
        return bytes<=8704*MiB ? 480 : 550;
    }
    static constexpr bool coverage_below(int64_t resident,int64_t all,int denominator) noexcept {
        return all>0 && resident>=0 && denominator>0 && resident<=(all-1)/denominator;
    }
};

constexpr bool is_wddm_discrete(bool windows,bool integrated,bool tcc) noexcept {
    return windows && !(integrated || tcc);
}
constexpr int wddm_vram_safety_floor_mib(uint64_t bytes) noexcept {
    return RtxCapacity{bytes}.display_floor();
}
constexpr int wddm_effective_reserve_mib(bool display,bool explicit_value,bool vision,
                                         int current,uint64_t bytes,const char* override_floor=nullptr) noexcept {
    if (!display || !bytes || (override_floor && *override_floor=='0')) return current;
    if (explicit_value && !(vision && current==700)) return current;
    return std::max(current,wddm_vram_safety_floor_mib(bytes));
}
inline constexpr int64_t kLateAllocMib=256;
constexpr int64_t wddm_late_alloc_mib(bool display,bool legacy,int64_t base=kLateAllocMib) noexcept {
    return legacy ? 0 : display ? 192 : base;
}
constexpr int low_vram_auto_reserve_mib(bool discrete,bool manual,int current,uint64_t bytes) noexcept {
    return discrete && !manual && current==700 ? RtxCapacity{bytes}.automatic_reserve() : current;
}
constexpr bool tiny_cache_rules_enabled(const char* p) noexcept {
    return p && *p=='1' && !p[1];
}
constexpr int low_vram_adapt_swaps(int requested,bool manual,int64_t cached,int64_t total) noexcept {
    if (manual || requested<=0 || total<=0) return requested;
    if (cached<=0) return 0;
    for (int factor : {8,4}) {
        if (RtxCapacity::coverage_below(cached,total,factor)) return std::min(requested,128/factor);
    }
    return requested;
}
inline int64_t low_vram_pin_slots(int64_t cached,int64_t total,const char* env) noexcept {
    if (total<=0 || cached<=0) return 0;
    if (!env || !*env) return RtxCapacity::coverage_below(cached,total,4) ? cached/4 : 0;
    char* end=nullptr;
    const double ratio=std::strtod(env,&end);
    if (end==env || *end || !std::isfinite(ratio) || ratio<=0) return 0;
    return int64_t(double(cached)*std::min(ratio,0.75));
}
inline bool l3_pf_auto_default(const char* env,uint64_t bytes,int64_t cached,int64_t total,int threads) noexcept {
    if (env && *env) return std::strtol(env,nullptr,10)!=0;
    return threads>=8 && bytes && bytes<=13*RtxCapacity::GiB && RtxCapacity::coverage_below(cached,total,2);
}

struct AutoCacheSlots { int64_t slots=0; bool late_priced=false; };
constexpr AutoCacheSlots auto_cache_slots(int64_t free,int64_t reserved,int64_t stride,
                                          int64_t minimum,int64_t deferred=kLateAllocMib) noexcept {
    if (stride<=0 || reserved<0 || free<=reserved) return {};
    const int64_t usable=free-reserved;
    // Test the bound before converting MiB to bytes, including user overrides.
    if (deferred>0 && deferred<=(usable>>20)) {
        const int64_t fit=(usable-(deferred<<20))/stride;
        if (fit>=std::max<int64_t>(1,minimum)) return {fit,true};
    }
    return {usable/stride,false};
}

struct KvGrowStart { bool on; bool from_cache; };
constexpr KvGrowStart kv_grow_start(bool elastic,bool vmm,bool indexed,bool source,int64_t top,int64_t floor) {
    return {elastic,elastic && top>floor && vmm && indexed && source};
}
constexpr int64_t kv_grow_target(int64_t used,int64_t step,int64_t cap) noexcept {
    if (used<=0 || cap<=0) return 0;
    if (used>=cap || step<=0) return cap;
    const int64_t partial=used%step;
    return partial ? used+std::min(step-partial,cap-used) : used;
}
constexpr int64_t next_periodic_checkpoint(int64_t anchor,int64_t done,int64_t stride) noexcept {
    constexpr auto none=(std::numeric_limits<int64_t>::max)();
    if (stride<=0 || anchor<0) return none;
    const auto pos=std::max(done,anchor);
    const auto until=stride-(pos-anchor)%stride;
    return none-pos<until ? none : pos+until;
}
constexpr bool dflash2_big_blackwell(int major,int minor,size_t bytes) noexcept {
    return major==12 && !minor && bytes>=48000000000ULL;
}
constexpr bool dflash2_blackwell_w8(int major,int minor,size_t bytes) noexcept {
    return major==12 && !minor && bytes>=15000000000ULL;
}
constexpr int dflash2_auto_cap(bool unified,int major,int minor,size_t bytes) noexcept {
    if (unified || dflash2_blackwell_w8(major,minor,bytes)) return 8;
    return major==12 ? 6 : 0;
}
constexpr bool dflash2_small_nvidia(bool cuda,size_t bytes) noexcept {
    return cuda && bytes<13*RtxCapacity::GiB;
}
constexpr int64_t mtp_draft_head_row_cap(int64_t native_stride,int64_t width,bool packed) noexcept {
    const auto minimum=std::max<int64_t>(native_stride,0);
    if (!packed || width<=0 || (width&31)) return minimum;
    return std::max(minimum,(width>>5)*18);
}
}
