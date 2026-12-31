#pragma once
#include "fourth.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <vector>

// One cold-first permutation drives both the VRAM bank on the RX 6900 XT
// and, in the pinned trial, its complement in each XTX's native plan.
namespace fourth {
// Staging and DFly reserve additional XTX memory. The lab rebuild
// supplies the same shape to the planner, the device and the test.
#ifndef HY41_XTX_COLD
#define HY41_XTX_COLD 36
#endif
constexpr int xtx_cold = HY41_XTX_COLD, xtx_hot = local - xtx_cold;
constexpr int owner_limit = 112 - 2 * xtx_cold;
static_assert(xtx_cold >= 36 && xtx_cold <= 44 && owner_limit >= 24);
// Stage the warmest experts below the pinned set. Keep both lookahead
// controls at the same width so only the DMA pacing changes.
#ifdef HY41_WINDOW
constexpr int stage_width = 2, ahead = HY41_WINDOW;
static_assert(ahead == 3 || ahead == 10);
#else
constexpr int stage_width = 12;
#endif
constexpr bool stage_candidate(int index) {
    return index >= xtx_cold - stage_width && index < xtx_cold;
}
struct Order {
    int index[layers + 1][local] = {};
    bool load(const char *path, int rank) {
        if (!path || rank < 0 || rank >= owners)
            return false;
        std::ifstream heat(path, std::ios::binary);
        std::vector<uint32_t> priority(65536);
        if (!heat.read((char *)priority.data(), priority.size() * sizeof(uint32_t)) || heat.peek() != EOF)
            return false;
        const int offset = base(rank), size = base(rank + 1) - offset;
        for (int l = 1; l <= layers; ++l) {
            std::vector<int> ids(size);
            std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int i, int j) {
                return priority[l * experts + offset + i] > priority[l * experts + offset + j];
            });
            for (int i = 0; i < size; ++i)
                index[l][ids[i]] = i;
        }
        return true;
    }
};
} // namespace fourth
