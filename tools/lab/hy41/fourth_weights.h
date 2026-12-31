#pragma once
#include "fourth.h"
#include <cstdint>
#include <cstring>

namespace fourth {
// The direct reader bypasses the engine's W4 relayout. Convert the model's
// signed, row-major I4 codes to the same t16k64 fragments the TP ranks use.
// Each dword's byte b holds elements b (low nibble) and b+4 (high).
inline void pack_codes(unsigned char *plane, int rows) {
    constexpr int tile_bytes = 16 * hidden / 2;
    static_assert(hidden % 64 == 0);
    unsigned char tile[tile_bytes];
    for (int row = 0; row < rows; row += 16, plane += tile_bytes) {
        std::memcpy(tile, plane, tile_bytes);
        for (int block = 0; block < hidden / 64; ++block) {
            for (int col = 0; col < 16; ++col) {
                const auto *src = tile + col * (hidden / 2) + block * 32;
                auto *dst = plane + (block * 32 + col) * 16;
                for (int step = 0; step < 4; ++step) {
                    // Interleave the two groups of four codes in each of
                    // two adjacent dwords, then deal to lanes col and col+16.
                    uint64_t x;
                    std::memcpy(&x, src + step * 8, sizeof x);
                    x = (x & 0xff0000ffff0000ffULL) | ((x & 0x0000ff000000ff00ULL) << 8) |
                        ((x >> 8) & 0x0000ff000000ff00ULL);
                    x = (x & 0xf00ff00ff00ff00fULL) | ((x & 0x00f000f000f000f0ULL) << 4) |
                        ((x >> 4) & 0x00f000f000f000f0ULL);
                    std::memcpy(dst + step * 4, &x, 4);
                    std::memcpy(dst + step * 4 + 256, reinterpret_cast<const unsigned char *>(&x) + 4, 4);
                }
            }
        }
    }
}

inline void pack_expert(unsigned char *data) {
    // Each code plane is followed by a BF16 scale per 128 inputs.
    constexpr int stride = hidden / 2 + 2 * (hidden / 128);
    static_assert(gate_bytes == 2 * hidden * stride && expert_bytes == 3 * hidden * stride);
    pack_codes(data, 2 * hidden);
    pack_codes(data + gate_bytes, hidden);
}
} // namespace fourth
