// A single M-banded IQ8R tiled row, using the unchanged native libr3d
// implementation and its native weight-format layout and relayout hooks.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r3d_i8_gemm_rows.h"
#include "r3d_plugin.h"  // upstream quantiser priority and operand shape

#include <array>
#include <iterator>
#include <string_view>

namespace {

// docs/evidence tile bench libr3 vs libr3d: the native tiled IQ8R row
// improves at M >= 65, but regresses decode and some M <= 64 shapes.
// Keep the measured boundary in the row constraint, not in a launcher.
constexpr int kMeasuredTiledMinM = 65;

// Derive every other constraint from the upstream tiled row, so the IQ8R
// dtype, group-256, K/N divisibility and minima cannot drift apart.
constexpr size_t kUpstreamMConstraint = 2;
static_assert(std::string_view(r3d_i8_gemm::halo_iq8r_tiled_constraints[kUpstreamMConstraint].key) == "M");
static_assert(r3d_i8_gemm::halo_iq8r_tiled_constraints[kUpstreamMConstraint].op == RAD_C_GE);
constexpr auto kWideConstraints = [] {
    constexpr auto& native = r3d_i8_gemm::halo_iq8r_tiled_constraints;
    std::array<RadConstraint, std::size(native)> constraints{};
    for (size_t i = 0; i < constraints.size(); ++i) constraints[i] = native[i];
    constraints[kUpstreamMConstraint].ival = kMeasuredTiledMinM;
    return constraints;
}();

constexpr RadKernelInfo kRow = [] {
    auto row = r3d_i8_gemm::halo_iq8r_tiled;
    row.name = "gemm_nt_q_iq8r_halo_tiled_bc";
    row.shape = "M >= 65, group 256, dtype i8a8h, K a multiple of 256, "
                "N a multiple of 128; same native IQ8R stored-weight layout";
    row.priority = r3d_i8_gemm::halo_iq8r_m16.priority + 1;
    row.constraints = kWideConstraints.data();
    row.n_constraints = static_cast<int>(kWideConstraints.size());
    return row;
}();

// gfx11 upstream has a single-group Hadamard row. The owned multi-group
// launcher below reuses that kernel unchanged for every 128-wide group.
extern "C" int r3d_bc_had_quant_act_fp8(const RadArgs*, RadStream);

const RadConstraint kHadConstraints[] = {
    RAD_CDIV("n", R3D_FP8_BLOCK),
    RAD_CEQ("group", R3D_FP8_BLOCK),
    RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kHadRow = {
    "had_quant_act_fp8_bc", "had_quant_act_fp8", "quant",
    "128-wide Hadamard followed by symmetric E4M3 quantisation",
    "n a multiple of 128, group 128",
    "bf16 input, row-major E4M3 codes and f32 scales",
    RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
    kHadConstraints, (int)(sizeof(kHadConstraints) / sizeof(kHadConstraints[0])),
    nullptr, 0, nullptr,
    nullptr, nullptr, r3d_bc_had_quant_act_fp8, nullptr, nullptr, nullptr,
    r3d_shape_had_quant_act_fp8, nullptr, nullptr, 0,
};

}  // namespace

// Expose only the plugin ABI; the source-included r3dh_* functions remain
// internal, including the original native tiled launcher used by kRow.
#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-bc", "0.0.1",
        "BigCherry RDNA3 IQ8R tiled row built from pristine native libr3d sources", "gfx1100",
    };
    return &info;
}
extern "C" int rad_kernel_schema_count(void) { return 0; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
extern "C" int rad_kernel_count(void) { return 2; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &kRow : i == 1 ? &kHadRow : nullptr; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int) { return 0; }
#pragma GCC visibility pop
