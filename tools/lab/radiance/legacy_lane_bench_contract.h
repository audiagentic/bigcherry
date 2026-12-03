#pragma once
// Measurement-only H06 contract. Delete with the legacy executor at H5.
#include "../../../engines/radiance/components/moe-remote/gemv_geometry.h"
#include <sstream>
#include <string>

namespace legacy_lane_bench {
namespace gg = r3_moe_gpu::gemv_geometry;
struct Parameters {
    int64_t m = 0, routed_rows = 0, top_k = 0, experts = 0;
    int64_t n0 = 0, n1 = 0, k = 0; // N includes gate AND up; K is hidden.
    int64_t lds_limit = 0; // supplied device budget; host validation is hypothetical
};
struct Geometry {
    uint32_t grid_x{}, grid_y{}, a_stride{}, out_stride{}, part_pitch{}, dynamic_lds{};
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
    if (p.k <= 0) return fail("NegativeOrZeroK");
    if (p.n0 <= 0 || p.n1 <= 0) return fail("NegativeOrZeroN");
    uint64_t nk[2];
    if (!gg::detail::multiply(p.n0, p.k, nk[0]) ||
        !gg::detail::multiply(p.n1, p.k, nk[1])) return fail("WeightSizeOverflow");
    if (p.k > UINT32_MAX || p.n0 > UINT32_MAX || p.n1 > UINT32_MAX ||
        p.experts > UINT16_MAX || p.top_k > UINT32_MAX) return fail("KernelArgumentOverflow");
    if (p.k % 128 || p.n0 % 2 || p.n1 % 2) return fail("LayoutAlignment");
    const auto layout = gg::required_lds_bytes(gg::Variant::W4H2, p.k, 128);
    if (!std::holds_alternative<gg::LdsLayout>(layout)) return fail("LdsGeometry");
    const auto lds = std::get<gg::LdsLayout>(layout);
    if (p.lds_limit <= 0 || lds.total_bytes > static_cast<uint64_t>(p.lds_limit))
        return fail("LdsLimitExceeded");
    const uint64_t n = std::max(p.n0, p.n1);
    uint64_t out_elements;
    if (!gg::detail::multiply(rows, n, out_elements) ||
        !gg::detail::multiply(out_elements, sizeof(uint16_t), g.output_bytes) ||
        !gg::detail::multiply(p.m, p.k, g.activation_bytes)) return fail("PlaneSizeOverflow");
    // moe_remote_gpu.h:914,997-1005: tile=64, two fused parts.
    g.grid_x = rows; g.grid_y = (n + 63) / 64;
    g.a_stride = p.k; g.out_stride = n; g.part_pitch = n / 2;
    g.dynamic_lds = lds.dynamic_bytes;
    for (int c = 0; c < 2; ++c) { g.code_bytes[c] = nk[c] / 2; g.scale_bytes[c] = nk[c] / 64; }
    refusal.clear();
    return true;
}
inline std::string describe(const Parameters& p, const Geometry& g) {
    std::ostringstream s;
    s << "measurement-only H06 gate_up lane_moe_gemv_w4h2<true>\n"
      << "M=" << p.m << " routed_rows=" << p.routed_rows << " top_k=" << p.top_k
      << " experts=" << p.experts << " N0=" << p.n0 << " N1=" << p.n1 << " K=" << p.k << '\n'
      << "W4NL64 code_row=K/2 scale_row=K/64 E4M3 weight_group=64 factor=2^-13\n"
      << "activation=token E4M3 group=128 scales=F32 output=sorted BF16 parts=2\n"
      << "grid=" << g.grid_x << ',' << g.grid_y << " block=256 dynamic_lds=" << g.dynamic_lds
      << " a_stride=" << g.a_stride << " out_stride=" << g.out_stride << " part_pitch=" << g.part_pitch << '\n'
      << "code_bytes_per_expert=" << g.code_bytes[0] << ',' << g.code_bytes[1]
      << " scale_bytes_per_expert=" << g.scale_bytes[0] << ',' << g.scale_bytes[1]
      << " activation_bytes=" << g.activation_bytes << " output_bytes=" << g.output_bytes << '\n'
      << "host geometry only; device caps, route payload, correctness and timing NOT validated\n";
    return s.str();
}
} // namespace legacy_lane_bench
