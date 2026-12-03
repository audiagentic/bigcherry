#pragma once
// Measurement-only H06/H07 contract. Delete with the legacy executor at H5.
#include "../../../engines/radiance/components/moe-remote/gemv_geometry.h"
#include <sstream>
#include <string>

namespace legacy_lane_bench {
namespace gg = r3_moe_gpu::gemv_geometry;
enum class Projection { GateUp, Down };
enum class Kernel { W4H2, OutputLane, Quad16 };
struct Parameters {
    int64_t m = 0, routed_rows = 0, top_k = 0, experts = 0;
    int64_t n0 = 0, n1 = 0, k = 0; // N includes gate AND up; K is hidden.
    int64_t lds_limit = 0; // supplied device budget; host validation is hypothetical
    Projection projection = Projection::GateUp;
    Kernel kernel = Kernel::W4H2;
    int64_t k1 = 0; // DOWN second parity K; k is first parity K.
};
struct Geometry {
    uint32_t grid_x{}, grid_y{}, a_stride{}, out_stride{}, part_pitch{}, dynamic_lds{};
    uint32_t block{}, static_lds{}, row_batch{};
    uint64_t code_bytes[2]{}, scale_bytes[2]{}, activation_bytes{}, output_bytes{};
};
inline bool validate(const Parameters& p, Geometry& g, std::string& refusal) {
    g = {};
    auto fail = [&](const char* s) { refusal = s; return false; };
    if (p.m <= 0 || p.top_k <= 0 || p.experts <= 0 || p.top_k > p.experts)
        return fail("TokenGeometry");
    uint64_t rows;
    if (!gg::detail::multiply(p.m, p.top_k, rows) || rows > INT32_MAX)
        return fail("RoutedRowsOverflow");
    // H06 accepts a dense route capacity, not a captured subset/dropped-route fixture.
    if (p.routed_rows != static_cast<int64_t>(rows)) return fail("TokenRowsMismatch");
    const bool down = p.projection == Projection::Down;
    const bool rows_kernel = p.kernel != Kernel::W4H2;
    const int64_t k1 = down ? p.k1 : p.k;
    if (p.k <= 0 || k1 <= 0) return fail("NegativeOrZeroK");
    if (p.n0 <= 0 || p.n1 <= 0) return fail("NegativeOrZeroN");
    uint64_t nk[2];
    if (!gg::detail::multiply(p.n0, p.k, nk[0]) ||
        !gg::detail::multiply(p.n1, k1, nk[1])) return fail("WeightSizeOverflow");
    if (k1 > UINT32_MAX || p.k > UINT32_MAX || p.n0 > UINT32_MAX || p.n1 > UINT32_MAX ||
        p.experts > UINT16_MAX || p.top_k > UINT32_MAX) return fail("KernelArgumentOverflow");
    if (p.k % 128 || k1 % 128 || (!down && (p.n0 % 2 || p.n1 % 2))) return fail("LayoutAlignment");
    if (down && p.n0 != p.n1) return fail("DownOutputMismatch");
    // Runner accurate_geometry (:899-904) requires full intermediate K128,
    // including GU half-widths. Row launches divide N without rounding.
    if (rows_kernel && !down && ((p.n0 / 2) % 128 || (p.n1 / 2) % 128))
        return fail("PrefillWidthAlignment");
    const uint32_t tile = p.kernel == Kernel::OutputLane ? 128 :
                          p.kernel == Kernel::Quad16 ? 32 : 64;
    if (rows_kernel && (p.n0 % tile || p.n1 % tile)) return fail("PrefillTileAlignment");
    if (rows_kernel && down && p.n0 % 128) return fail("PrefillHiddenAlignment");
    if (rows_kernel) {
        g.block = 128;
        g.row_batch = p.kernel == Kernel::OutputLane ? 8 : 16;
        // moe_lane_gemm.h:702-706,864-866; uint4=16 bytes, float/u32=4.
        g.static_lds = p.kernel == Kernel::OutputLane
            ? 2 * 16 * 129 * 4 + 2 * 8 * 16 * 16 + 2 * 8 * 4 + 8 * 4 + 16 * 4
            : 2 * 16 * 16 * 16 + 2 * 16 * 4 + 16 * 4;
    } else {
        const auto layout = gg::required_lds_bytes(gg::Variant::W4H2, std::max(p.k, k1), 128);
        if (!std::holds_alternative<gg::LdsLayout>(layout)) return fail("LdsGeometry");
        const auto lds = std::get<gg::LdsLayout>(layout);
        g.dynamic_lds = lds.dynamic_bytes; g.static_lds = lds.static_bytes; g.block = 256;
    }
    if (p.lds_limit <= 0 || uint64_t(g.dynamic_lds) + g.static_lds > uint64_t(p.lds_limit))
        return fail("LdsLimitExceeded");
    const uint64_t n = std::max(p.n0, p.n1);
    uint64_t out_elements;
    if (!gg::detail::multiply(rows, n, out_elements) ||
        !gg::detail::multiply(out_elements, sizeof(uint16_t), g.output_bytes) ||
        !gg::detail::multiply(down ? rows : uint64_t(p.m), std::max(p.k, k1), g.activation_bytes)) return fail("PlaneSizeOverflow");
    // moe_remote_gpu.h:914-915 GEMV ceil grids; :942-983/:1080-1101 row grids.
    g.grid_x = rows_kernel ? p.experts : rows; g.grid_y = (n + tile - 1) / tile;
    g.a_stride = std::max(p.k, k1); g.out_stride = n; g.part_pitch = down ? 0 : n / 2;
    for (int c = 0; c < 2; ++c) { g.code_bytes[c] = nk[c] / 2; g.scale_bytes[c] = nk[c] / 64; }
    refusal.clear();
    return true;
}
// Supplied/queried caps, separate from hypothetical host geometry budgets.
struct Capabilities {
    uint32_t block_lds, dynamic_lds, static_lds, active_blocks, max_threads;
    bool available;
};
inline bool validate_caps(const Geometry& g, const Capabilities& c, std::string& refusal) {
    auto fail = [&](const char* s) { refusal = s; return false; };
    if (!c.available) return fail("KernelUnavailable");
    if (g.block > c.max_threads) return fail("KernelThreadsExceeded");
    if (g.dynamic_lds > c.dynamic_lds) return fail("KernelDynamicLdsExceeded");
    if (uint64_t(g.dynamic_lds) + std::max(g.static_lds, c.static_lds) > c.block_lds)
        return fail("BlockLdsExceeded");
    if (!c.active_blocks) return fail("OccupancyUnavailable");
    refusal.clear(); return true;
}
inline std::string describe(const Parameters& p, const Geometry& g) {
    std::ostringstream s;
    s << "measurement-only H07 " << (p.projection == Projection::Down ? "down" : "gate_up")
      << " kernel=" << (p.kernel == Kernel::W4H2 ? "W4H2" : p.kernel == Kernel::OutputLane ? "OutputLane" : "Quad16") << '\n'
      << "M=" << p.m << " routed_rows=" << p.routed_rows << " top_k=" << p.top_k
      << " experts=" << p.experts << " N0=" << p.n0 << " N1=" << p.n1 << " K=" << p.k << " K1=" << (p.projection == Projection::Down ? p.k1 : p.k) << '\n'
      << "W4NL64 code_row=K/2 scale_row=K/64 E4M3 weight_group=64 factor=2^-13\n"
      << "activation=" << (p.projection == Projection::Down ? "sorted" : "token") << " E4M3 group=128 scales=F32 output=sorted BF16\n"
      << "grid=" << g.grid_x << ',' << g.grid_y << " block=" << g.block << " dynamic_lds=" << g.dynamic_lds << " static_lds_source=" << g.static_lds << " row_batch=" << g.row_batch
      << " a_stride=" << g.a_stride << " out_stride=" << g.out_stride << " part_pitch=" << g.part_pitch << '\n'
      << "code_bytes_per_expert=" << g.code_bytes[0] << ',' << g.code_bytes[1]
      << " scale_bytes_per_expert=" << g.scale_bytes[0] << ',' << g.scale_bytes[1]
      << " activation_bytes=" << g.activation_bytes << " output_bytes=" << g.output_bytes << '\n'
      << "host geometry only; device caps, route payload, correctness and timing NOT validated\n";
    return s.str();
}
} // namespace legacy_lane_bench
