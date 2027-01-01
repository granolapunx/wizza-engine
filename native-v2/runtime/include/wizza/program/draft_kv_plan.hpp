#pragma once
#include <charconv>
#include <cstring>

namespace wizza::program::draft_kv {
inline bool split_env_on(const char* value) {
    if (!value || !*value) return false;
    const auto end=value+std::strlen(value);
    int level=0;
    auto parsed=std::from_chars(value,end,level);
    return parsed.ec==std::errc{} && parsed.ptr==end && level!=0;
}

struct Plan {
    bool try_batched=false;
    const char* why=nullptr;
};
constexpr Plan plan(bool mtp,bool split,bool opt_in,bool native_embed) {
    if (!mtp || (split && !opt_in)) return {};
    if (split && !native_embed) return {false,"Wizza split draft KV requires native GGUF embeddings on the final stage"};
    return {true,nullptr};
}
}
