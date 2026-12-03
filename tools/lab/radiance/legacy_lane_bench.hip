// Measurement-only; no execution mode in H06. Delete with legacy executor at H5.
#include "legacy_lane_bench_contract.h"
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "moe_lane_gemm.h"
#include <charconv>
#include <iostream>

namespace legacy_lane_bench {
// Compile-checked launch skeleton only, deliberately unreachable from main.
// Mirrors moe_remote_gpu.h:56-80 (actual attrs/occupancy), :106-108
// (W4H2<TOKEN>, 256 threads), :914 (grid), :997-1005 (GU arguments).
// No Runner, model, transport, allocator or scheduler is instantiated.
hipError_t launch_gate_up_skeleton(const Parameters& p, uint32_t block_lds,
    hipStream_t stream, const uint8_t* aq, const float* as, const int32_t* sorted,
    const int32_t* off, void* const* code0, void* const* scale0,
    void* const* code1, void* const* scale1, uint16_t* out) {
    Geometry g; std::string refusal;
    if (!validate(p, g, refusal)) return hipErrorInvalidValue;
    const void* kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_gemv_w4h2<true>);
    hipFuncAttributes attrs{};
    auto err = hipFuncGetAttributes(&attrs, kernel);
    if (err != hipSuccess) return err;
    if (attrs.sharedSizeBytes > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t dynamic_limit = attrs.maxDynamicSharedSizeBytes > 0
        ? static_cast<uint32_t>(attrs.maxDynamicSharedSizeBytes) : block_lds;
    int active = 0;
    if (g.dynamic_lds > dynamic_limit || uint64_t(g.dynamic_lds) + attrs.sharedSizeBytes > block_lds)
        return hipErrorInvalidValue;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, g.dynamic_lds);
    if (err != hipSuccess) return err;
    gg::Capabilities caps{block_lds, dynamic_limit, static_cast<uint32_t>(attrs.sharedSizeBytes),
                          static_cast<uint32_t>(std::max(active, 0)), true, false};
    const auto choice = gg::choose_stage(true, gg::Variant::W4H2, p.k, p.k, 128, caps);
    const auto* selected = std::get_if<gg::Gemv>(&choice);
    if (!selected) return hipErrorInvalidValue; // never fall back to another implementation
    const r3_moe_gpu::LaneShape shape{static_cast<uint32_t>(p.k), static_cast<uint32_t>(p.top_k),
        128, static_cast<uint32_t>(p.experts), 0, 0}; // world/slots unused by W4H2
    hipLaunchKernelGGL((r3_moe_gpu::lane_moe_gemv_w4h2<true>), dim3(g.grid_x, g.grid_y),
        dim3(256), selected->dynamic_lds, stream, aq, as, sorted, off, shape.top_k,
        code0, scale0, code1, scale1, static_cast<uint32_t>(p.n0), static_cast<uint32_t>(p.n1),
        shape.hidden, shape.hidden, g.a_stride, g.out_stride, out, g.part_pitch, shape);
    return hipGetLastError();
}
} // namespace legacy_lane_bench

int main(int argc, char** argv) {
    using namespace legacy_lane_bench;
    Parameters p;
    bool mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--describe" || arg == "--validate-only") { mode = true; continue; }
        int64_t* value = nullptr;
        if (arg == "--m") value = &p.m;
        else if (arg == "--routed-rows") value = &p.routed_rows;
        else if (arg == "--top-k") value = &p.top_k;
        else if (arg == "--experts") value = &p.experts;
        else if (arg == "--n0") value = &p.n0;
        else if (arg == "--n1") value = &p.n1;
        else if (arg == "--k") value = &p.k;
        else if (arg == "--lds-limit") value = &p.lds_limit;
        if (!value || ++i == argc) { std::cerr << "ArgumentError: " << arg << '\n'; return 2; }
        const std::string text = argv[i];
        const auto result = std::from_chars(text.data(), text.data() + text.size(), *value);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
            std::cerr << "ArgumentError: " << arg << '\n'; return 2;
        }
    }
    if (!mode) { std::cerr << "ModeRequired: --describe or --validate-only; no device execution supported\n"; return 2; }
    Geometry g; std::string refusal;
    if (!validate(p, g, refusal)) { std::cerr << refusal << '\n'; return 2; }
    std::cout << describe(p, g);
    return 0;
}
