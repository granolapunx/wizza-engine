#pragma once
#include <algorithm>

namespace wizza::core {
struct LookupDefaultIn {
    bool env_off{}, narrow_window{}, serve{}, multi_gpu{}, layer_split{};
    bool batch{}, dflash2{}, lookup_chain{}, suffix_draft{}, spec_at_least_2{};
};

constexpr int default_lookup_max_t(const LookupDefaultIn& config) {
    const bool local = config.serve && !config.batch && !config.multi_gpu && !config.layer_split;
    const bool suffix = config.spec_at_least_2 && config.suffix_draft && !config.lookup_chain;
    if (config.env_off || !local || !suffix || config.dflash2) return 0;
    return config.narrow_window ? 12 : 0;
}

// The forward pass may validate a longer deterministic suffix or mixed chain.
// Never ask the masked-token head for more than seven sampled candidates.
struct VerifyWidths {
    int neural, target;
    static constexpr VerifyWidths plan(int requested,int cap,int lookup,int compiled) {
        const int draft=std::clamp(requested,1,cap>0 ? std::min(cap,8) : 8);
        const int wide=std::min(compiled,lookup);
        return {draft,wide>=12 ? std::max(wide,draft) : draft};
    }
};
}
