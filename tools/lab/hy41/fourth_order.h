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
// Read once per process, before any placement or upload. Both the
// planner and expert device inherit the same settings from the front.
inline int setting(const char* name, int low, int high) {
    const char* text = std::getenv(name);
    if (!text || !*text) return -1;
    char* end = nullptr;
    const long n = std::strtol(text, &end, 10);
    return !*end && n >= low && n <= high ? int(n) : -1;
}
inline int bank_width(int rank) {
    static const int widths[owners] = {setting("HY41_OWNER_CAPACITY", 1, copies),
                                        setting("HY41_COLD_1", 1, copies),
                                        setting("HY41_COLD_2", 1, copies)};
    return unsigned(rank) < owners ? widths[rank] : -1;
}
inline int pinned_count(int rank) { return hy41_split::current().width(rank) - bank_width(rank); }
// Stage the warmest experts below the pinned set. Keep both lookahead
// controls at the same width so only the DMA pacing changes.
#ifdef HY41_WINDOW
constexpr int stage_width = 2, ahead = HY41_WINDOW;
static_assert(ahead == 3 || ahead == 10);
#else
constexpr int stage_width = 12;
#endif
inline bool stage_candidate(int rank, int index) {
    return index >= bank_width(rank) - stage_width && index < bank_width(rank);
}
struct Order {
    int index[layers + 1][local] = {};
    bool load(const char *path, int rank) {
        if (!path || !hy41_split::current().valid() || rank < 0 || rank >= owners)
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
