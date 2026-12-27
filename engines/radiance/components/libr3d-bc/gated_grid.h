#pragma once
#include <algorithm>

namespace bc::quant {
constexpr bool native_gated(long long rows) { return rows >= 512; }

struct Grid {
    unsigned blocks, threads;
    bool chained;
};

// Caller checks nonempty IQ8R geometry. Match the existing gate's wave cap
// and pack several narrow rows together to avoid one-wave workgroups.
inline Grid gated_grid(unsigned rows, unsigned width, bool chain) {
    const unsigned groups = width / 256;
    const unsigned limit = width >= 8192 ? 1u << 24 : width >= 4096 ? 120 : 72;
    const unsigned waves = std::min(groups, rows <= 32 ? 32u : rows <= limit ? 16u : 8u);
    unsigned packed = 1;
    if (groups == 1 && rows > 1)
        packed = rows <= 4 ? rows : 8;
    if (groups == 2 && rows >= 256)
        packed = 4;
    return {(rows + packed - 1) / packed, waves * packed * 32, chain && rows <= 64};
}
} // namespace bc::quant
