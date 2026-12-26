#pragma once
#include "sha256.h"
#include <rad_format.h>
#include <stdexcept>

namespace bc::serving {
// Match plan_cache.cpp container_identity() on the already opened container.
// Only the directory tables are read. Never walk the tensor payload.
inline std::string expert_container_identity(const uint8_t* base, uint64_t size, const RadFileHeader& h) {
    if (!base || size < sizeof h) throw std::invalid_argument("invalid expert container");
    Sha256 hash;
    hash.update(std::to_string(size) + "\n");
    auto table = [&](uint64_t off, uint64_t count, size_t stride) {
        if (off > size || count > (size - off) / stride)
            throw std::invalid_argument("expert container table outside file");
        hash.update(std::string_view(reinterpret_cast<const char*>(base + off), count * stride));
    };
    table(0, 1, sizeof h);
    table(h.dir_off, h.dir_count, sizeof(RadFileEntry));
    table(h.plane_off, h.plane_count, sizeof(RadFilePlane));
    table(h.enc_off, h.enc_count, sizeof(RadEncoding));
    return hash.hex_digest();
}
} // namespace bc::serving
