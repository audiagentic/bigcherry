// Structural admission for the private Hy4.1 RAM conversion and direct expert reads.
#pragma once
#include "fourth.h"
#include "rad_format.h"
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace fourth {
struct Directory {
    RadFileHeader header{};
    std::vector<char> strings;
    std::vector<RadFileEntry> entries;
    std::vector<RadFilePlane> planes;
    std::vector<RadEncoding> encodings;

    template<class T>
    bool table(std::istream& input, uint64_t off, uint64_t n, std::vector<T>& out) {
        if (!n || off < sizeof(header) || off > header.data_off ||
            n > (header.data_off - off) / sizeof(T)) return false;
        out.resize(n);
        return bool(input.seekg(off).read(reinterpret_cast<char*>(out.data()), n * sizeof(T)));
    }

    bool read(std::istream& in) {
        auto& h = header;
        if (!in.seekg(0).read(reinterpret_cast<char*>(&h), sizeof(h)) ||
            h.magic != RAD_MAGIC || h.version != RAD_FORMAT_VER ||
            !in.seekg(0, std::ios::end) || in.tellg() != std::streamoff(h.file_bytes) ||
            h.data_off > h.file_bytes || h.data_off > (256u << 20) ||
            h.data_bytes > h.file_bytes - h.data_off ||
            !table(in, h.str_off, h.str_bytes, strings) || strings.back() ||
            h.arch_id >= strings.size() || std::strcmp(strings.data() + h.arch_id, "hyv4flash") ||
            !table(in, h.dir_off, h.dir_count, entries) ||
            !table(in, h.plane_off, h.plane_count, planes) ||
            !table(in, h.enc_off, h.enc_count, encodings)) return false;
        for (const auto& e : entries) {
            if (e.name >= strings.size() || e.enc >= encodings.size() ||
                !e.n_planes || e.plane_first > planes.size() || e.n_planes > planes.size() - e.plane_first ||
                e.offset < h.data_off || e.offset > h.file_bytes || e.bytes > h.file_bytes - e.offset) return false;
            uint64_t next = e.offset;
            for (unsigned i = 0; i < e.n_planes; ++i) {
                const auto& p = planes[e.plane_first + i];
                if (p.offset < next || p.offset > e.offset + e.bytes ||
                    p.bytes > e.offset + e.bytes - p.offset) return false;
                next = p.offset + p.bytes;
            }
        }
        return true;
    }

    // Store absolute offsets in logical model order. Gate/up and down
    // are copied together, so both records must be present and contiguous.
    bool ram(std::vector<uint64_t>& offsets) const {
        const auto w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
        const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 1, 0);
        int tables = 0;
        offsets.assign(layers * experts, 0);
        std::vector<uint64_t> down(offsets.size());
        for (const auto& e : entries) {
            const auto* name = strings.data() + e.name;
            const auto& a = planes[e.plane_first];
            if (std::strstr(name, "engram_table.weight")) {
                if (!rad_enc_equal(&fp8, &encodings[e.enc]) || e.rank != 2 || e.shape[1] != 96 ||
                    e.shape[0] <= 0 || e.n_planes != 2 || a.bytes % 96 || a.bytes / 96 != uint64_t(e.shape[0]) ||
                    planes[e.plane_first + 1].bytes != a.bytes / 48) return false;
                ++tables;
            }
            if (e.expert < 0) continue;
            if (e.layer < 1 || e.layer > layers || e.expert >= experts || e.slot < 0 || e.slot > 1 ||
                e.rank != 2 || e.shape[1] != hidden || e.shape[0] != (e.slot ? hidden : 2 * hidden) ||
                e.n_planes != 2 || !rad_enc_equal(&w4, &encodings[e.enc])) return false;
            const auto& b = planes[e.plane_first + 1];
            if (a.offset != e.offset || a.bytes != uint64_t(e.shape[0]) * hidden / 2 ||
                b.offset != e.offset + a.bytes || b.bytes != a.bytes / 32 ||
                e.bytes != a.bytes + b.bytes) return false;
            auto& pos = (e.slot ? down : offsets)[(e.layer - 1) * experts + e.expert];
            if (pos) return false;
            pos = e.offset;
        }
        for (size_t i = 0; i < offsets.size(); ++i)
            if (!offsets[i] || down[i] != offsets[i] + gate_bytes) return false;
        return tables == 4;
    }
};
} // namespace fourth
