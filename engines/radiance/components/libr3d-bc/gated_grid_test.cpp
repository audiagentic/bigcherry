// Enumerate the wave ownership used by gated_iq8r, including partial final blocks.
#include "gated_grid.h"
#include <vector>

int main() {
    static_assert(!bc::quant::native_gated(0) && !bc::quant::native_gated(511));
    static_assert(bc::quant::native_gated(512) && bc::quant::native_gated(2048));
    for (unsigned width : {256, 512, 768, 2304, 4096, 5120, 7424, 8192, 9984, 16640}) {
        const auto groups = width / 256;
        for (unsigned rows : {1, 2, 4, 5, 8, 9, 32, 33, 64, 65, 72, 73, 120, 121, 255, 256, 257, 511, 512, 513, 2048}) {
            const auto grid = bc::quant::gated_grid(rows, width, true);
            if (grid.chained != (rows <= 64) || bc::quant::gated_grid(rows, width, false).chained)
                return 1;
            if (!grid.threads || grid.threads > 1024 || grid.threads % 32)
                return 2;
            const unsigned waves = grid.threads / 32;
            const unsigned packed = waves > groups ? waves / groups : 1;
            std::vector<unsigned> writes(rows * groups);
            for (unsigned block = 0; block < grid.blocks; ++block)
                for (unsigned wave = 0; wave < waves; ++wave) {
                    const auto row = block * packed + wave / groups;
                    if (row >= rows)
                        continue;
                    for (unsigned g = wave % groups; g < groups; g += waves)
                        ++writes[row * groups + g];
                }
            for (auto count : writes)
                if (count != 1)
                    return 3;
        }
    }
}
