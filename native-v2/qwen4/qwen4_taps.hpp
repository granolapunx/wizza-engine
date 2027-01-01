#pragma once
#include <algorithm>
#include <vector>

namespace wizza::qwen4 {
// The target determines the training convention. The two bundled DF2P
// headers can have the same source tag, even when they read different tensors.
struct DraftTaps {
    enum Kind { Automatic = -1, BlockInput = 0, PreMean = 1, PostMean = 2 };
    int kind = Automatic;
    int slot[64]{};

    bool configure(int depth, int width, const std::vector<int>& ids, int requested) {
        if (depth < 1 || depth > 64 || ids.empty() || ids.size() > 64) return false;
        if (requested == Automatic) {
            if (depth == 40 && width == 2048) requested = BlockInput;
            else if (depth == 48 && width == 2560) requested = PostMean;
            else return false;
        }
        if (requested < BlockInput || requested > PostMean) return false;
        std::fill_n(slot, 64, -1);
        for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
            int id = ids[i];
            if (id < 0 || id >= depth) return false;
            // A trained block input follows the requested residual update.
            int read_at = id + (requested == BlockInput);
            if (read_at >= depth || slot[read_at] != -1) return false;
            slot[read_at] = i;
        }
        kind = requested;
        return true;
    }
};
} // namespace wizza::qwen4
