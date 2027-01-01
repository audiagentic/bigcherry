#pragma once

#include <array>
#include <cstdlib>

// Logical ranks of the single-attention-owner + projection-pair algorithm.
// The selected GPUs and the number of whole experts on each are runtime data.
namespace hy41_split {
constexpr int ranks = 3, total = 512, max_width = 256;
struct Split {
    std::array<int, ranks + 1> edge{};
    bool valid() const { return edge.back() == total; }
    int width(int rank) const { return edge[rank + 1] - edge[rank]; }
};

inline Split parse(const char* text) {
    Split split;
    if (!text) return {};
    for (int i = 0; i < ranks; ++i) {
        if (*text < '0' || *text > '9') return {};
        char* end = nullptr;
        const long count = std::strtol(text, &end, 10);
        // Experts are placed in complete four-expert groups. A full
        // expert-device bank must fit in each rank's original range.
        if (count < 96 || count > max_width || count % 4 ||
            *end != (i + 1 == ranks ? '\0' : ',')) return {};
        split.edge[i + 1] = split.edge[i] + int(count);
        if (*end) text = end + 1;
    }
    return split.valid() ? split : Split{};
}
inline const Split& current() {
    static const Split split = parse(std::getenv("HY41_EXPERT_COUNTS"));
    return split;
}
} // namespace hy41_split
