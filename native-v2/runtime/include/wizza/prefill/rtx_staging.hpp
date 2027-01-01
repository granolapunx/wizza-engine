#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace wizza::prefill {
// One decision table for the entry, host share and corresponding scratch.
// Unknown values preserve the device-specific default.
enum class Switch { automatic, off, on };
constexpr Switch parse_stage(const char* text) noexcept {
    if (!text || !*text || text[1]) return Switch::automatic;
    return *text=='0' ? Switch::off : *text=='1' ? Switch::on : Switch::automatic;
}
constexpr bool staged_fo_switch(const char* value) { return parse_stage(value)==Switch::on; }
constexpr bool staged_fo_decide(const char* value,bool fallback) {
    switch (parse_stage(value)) {
    case Switch::on: return true;
    case Switch::off: return false;
    default: return fallback;
    }
}
constexpr bool staged_fo_class_default(bool own,bool all_fused,bool ready) {
    if (!ready) return false;
    return own || all_fused;
}
constexpr bool share_layer_keeps_own_kernels(bool own,const char* setting,int64_t local_rows) {
    return !local_rows || staged_fo_decide(setting,own);
}
constexpr bool staged_entry_layer(bool mmq,bool fused,bool enabled) {
    return mmq ? true : enabled && fused;
}
constexpr long long short_read_default(long long user,bool tested,bool fused,bool staged,
                                      bool folded=false,bool blackwell=false) {
    if (!staged) return user;
    if (!folded && tested && fused) return 24;
    return blackwell ? 16 : user;
}
constexpr bool plain_takes_discrete_floor(bool fused,bool discrete,const char* setting) {
    return discrete && fused && staged_fo_decide(setting,true);
}
constexpr int64_t floor_with_share(bool discrete,int64_t shared,int64_t normal) {
    if (!discrete) return shared<=0 ? normal : shared;
    return normal<1536 ? 1536 : normal;
}
constexpr int64_t fp16_buf_tokens(int64_t chunk,bool fused,int64_t stream_rows) {
    if (chunk<=0 || (fused && stream_rows<=1)) return 0;
    return fused && chunk>=stream_rows ? stream_rows-1 : chunk;
}
inline bool warm_gemm_wanted(const std::vector<std::string>& targets,const char* setting) {
    auto arch=[](std::string_view name) { return name.substr(0,name.find(':')); };
    if (setting && (*setting=='1' || *setting=='0')) return *setting=='1';
    if (targets.size()<2) return true;
    const auto first=arch(targets.front());
    return std::all_of(targets.begin()+1,targets.end(),[&](const auto& target){return arch(target)==first;});
}
}
