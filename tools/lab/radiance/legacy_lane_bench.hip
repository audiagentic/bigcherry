// Measurement-only; no execution mode in H06/H07. Delete with legacy executor at H5.
#include "legacy_lane_bench_contract.h"
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "moe_lane_gemm.h"
#include <charconv>
#include <iostream>

namespace legacy_lane_bench {
// Unreachable from main. Production: moe_remote_gpu.h:914-915 grids,
// :942-952 Quad16 GU, :973-983 OutputLane GU, :1080-1101 rows DOWN,
// :997-1005 GU GEMV, :1124-1132 DOWN GEMV. No executor is linked.
template<bool TOKEN, Kernel FORM>
hipError_t launch_skeleton(const Parameters& p, uint32_t block_lds,
    hipStream_t stream, const uint8_t* aq, const float* as, const int32_t* sorted,
    const int32_t* off, void* const* code0, void* const* scale0,
    void* const* code1, void* const* scale1, uint16_t* out) {
    if ((p.projection == Projection::GateUp) != TOKEN || p.kernel != FORM)
        return hipErrorInvalidValue;
    Geometry g; std::string refusal;
    if (!validate(p, g, refusal)) return hipErrorInvalidValue;
    const void* kernel;
    if constexpr (FORM == Kernel::W4H2)
        kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_gemv_w4h2<TOKEN>);
    else if constexpr (FORM == Kernel::OutputLane)
        kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_rows_w4_outputlane<TOKEN, r3_moe_gpu::kOutputLaneRB>);
    else kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_rows_w4_quaddpp<TOKEN, r3_moe_gpu::kQuadDppRB>);
    hipFuncAttributes attrs{};
    auto err = hipFuncGetAttributes(&attrs, kernel);
    if (err != hipSuccess) return err;
    if (attrs.sharedSizeBytes > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t dynamic_limit = attrs.maxDynamicSharedSizeBytes > 0
        ? static_cast<uint32_t>(attrs.maxDynamicSharedSizeBytes) : block_lds;
    int active = 0;
    // Precheck without querying occupancy for an impossible LDS request.
    Capabilities actual{block_lds, dynamic_limit, static_cast<uint32_t>(attrs.sharedSizeBytes),
                        1, static_cast<uint32_t>(std::max(attrs.maxThreadsPerBlock, 0)), true};
    if (!validate_caps(g, actual, refusal)) return hipErrorInvalidValue;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, g.block, g.dynamic_lds);
    if (err != hipSuccess) return err;
    actual.active_blocks = static_cast<uint32_t>(std::max(active, 0));
    if (!validate_caps(g, actual, refusal)) return hipErrorInvalidValue;
    const uint32_t k1 = TOKEN ? p.k : p.k1;
    if constexpr (FORM == Kernel::W4H2) {
        gg::Capabilities caps{block_lds, dynamic_limit, static_cast<uint32_t>(attrs.sharedSizeBytes),
                              static_cast<uint32_t>(active), true, false};
        if (!std::holds_alternative<gg::Gemv>(gg::choose_stage(true, gg::Variant::W4H2, p.k, k1, 128, caps)))
            return hipErrorInvalidValue;
        const r3_moe_gpu::LaneShape shape{TOKEN ? uint32_t(p.k) : uint32_t(p.n0),
            uint32_t(p.top_k), 128, uint32_t(p.experts), 0, 0};
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_gemv_w4h2<TOKEN>), dim3(g.grid_x, g.grid_y),
            dim3(256), g.dynamic_lds, stream, aq, as, sorted, off, uint32_t(p.top_k),
            code0, scale0, code1, scale1, uint32_t(p.n0), uint32_t(p.n1),
            uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch, shape);
    } else if constexpr (FORM == Kernel::OutputLane) {
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_outputlane<TOKEN, r3_moe_gpu::kOutputLaneRB>),
            dim3(g.grid_x, g.grid_y), dim3(r3_moe_gpu::kOutputLaneN), 0, stream,
            aq, as, sorted, off, uint32_t(p.top_k), code0, scale0, code1, scale1,
            uint32_t(p.n0), uint32_t(p.n1), uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch);
    } else {
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_quaddpp<TOKEN, r3_moe_gpu::kQuadDppRB>),
            dim3(g.grid_x, g.grid_y), dim3(128), 0, stream,
            aq, as, sorted, off, uint32_t(p.top_k), code0, scale0, code1, scale1,
            uint32_t(p.n0), uint32_t(p.n1), uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch);
    }
    return hipGetLastError();
}
// Explicitly instantiate every form without giving main any launch path.
#define INSTANTIATE(T, F) template hipError_t launch_skeleton<T, Kernel::F>(const Parameters&, uint32_t, hipStream_t, const uint8_t*, const float*, const int32_t*, const int32_t*, void* const*, void* const*, void* const*, void* const*, uint16_t*);
INSTANTIATE(true, W4H2)
INSTANTIATE(false, W4H2)
INSTANTIATE(true, OutputLane)
INSTANTIATE(false, OutputLane)
INSTANTIATE(true, Quad16)
INSTANTIATE(false, Quad16)
#undef INSTANTIATE
} // namespace legacy_lane_bench

int main(int argc, char** argv) {
    using namespace legacy_lane_bench;
    Parameters p;
    bool mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--describe" || arg == "--validate-only") { mode = true; continue; }
        if (arg == "--projection" || arg == "--kernel") {
            if (++i == argc) { std::cerr << "ArgumentError: " << arg << '\n'; return 2; }
            const std::string v = argv[i];
            if (arg == "--projection" && v == "gate-up") p.projection = Projection::GateUp;
            else if (arg == "--projection" && v == "down") p.projection = Projection::Down;
            else if (arg == "--kernel" && v == "w4h2") p.kernel = Kernel::W4H2;
            else if (arg == "--kernel" && v == "outputlane") p.kernel = Kernel::OutputLane;
            else if (arg == "--kernel" && v == "quad16") p.kernel = Kernel::Quad16;
            else { std::cerr << "SelectorError: " << arg << '\n'; return 2; }
            continue;
        }
        int64_t* value = nullptr;
        if (arg == "--m") value = &p.m;
        else if (arg == "--routed-rows") value = &p.routed_rows;
        else if (arg == "--top-k") value = &p.top_k;
        else if (arg == "--experts") value = &p.experts;
        else if (arg == "--n0") value = &p.n0;
        else if (arg == "--n1") value = &p.n1;
        else if (arg == "--k") value = &p.k;
        else if (arg == "--k1") value = &p.k1;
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
