// Compare 64 evenly spaced windows of 64 rows in each pinned HY01 table.
// Offsets are derived from the original file, independently of the new directory.
#include "model_directory.h"
#include "rad_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

static void read_at(int fd, void *data, size_t bytes, size_t offset) {
    if (pread(fd, data, bytes, offset) != static_cast<ssize_t>(bytes)) {
        std::fprintf(stderr, "incomplete read at %zu\n", offset);
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int original = open(argv[1], O_RDONLY);
    int packed = open(argv[2], O_RDONLY);
    if (original < 0 || packed < 0) return 2;
    std::ifstream source(argv[1], std::ios::binary), result(argv[2], std::ios::binary);
    fourth::Directory before, after;
    std::vector<uint64_t> offsets;
    if (!before.read(source) || !after.read(result) || !after.ram(offsets)) return 2;
    const auto& header = before.header;
    const auto& entries = before.entries;
    int seen = 0;
    for (const auto &entry : entries) {
        if (!std::strstr(before.strings.data() + entry.name, "engram_table.weight")) continue;
        const auto plain = rad_enc_plain(RAD_BF16);
        if (!rad_enc_equal(&plain, &before.encodings[entry.enc]) || entry.shape[1] != 96) return 2;
        size_t rows = entry.shape[0];
        if (rows < 64 || rows > header.file_bytes / 192 || entry.bytes != rows * 192 ||
            entry.offset > header.file_bytes - entry.bytes) return 2;
        size_t scales = (entry.offset + rows * 96 + 255) & ~size_t(255);
        double err = 0, norm = 0, peak = 0;
        for (size_t i = 0; i < 64; ++i) {
            size_t row = (rows - 64) * i / 63;
            uint16_t bf[64 * 96], scale[64];
            uint8_t code[64 * 96];
            read_at(original, bf, sizeof(bf), entry.offset + row * 192);
            read_at(packed, code, sizeof(code), entry.offset + row * 96);
            read_at(packed, scale, sizeof(scale), scales + row * 2);
            for (int j = 0; j < 64 * 96; ++j) {
                double x = rad_bf16_to_f32(bf[j]);
                double y = rad_fp8e4m3_to_f32(code[j]) * rad_bf16_to_f32(scale[j / 96]);
                if (!std::isfinite(x) || !std::isfinite(y)) return 1;
                err += (x - y) * (x - y);
                norm += x * x;
                peak = std::max(peak, std::abs(x - y));
            }
        }
        if (!(norm > 0)) return 1;
        std::printf("table %d rows %zu relative_l2 %.7f max_abs %.7f\n",
                    ++seen, rows, std::sqrt(err / norm), peak);
    }
    return seen == 4 ? 0 : 1;
}
