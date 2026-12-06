// RUM32: a single override row, shared by libr4d-bc and libr2d-bc (BC_PLUGIN_NAME, BC_PLUGIN_ARCH come from the build). Schemas are Radiance's, and the
// operand shape hook is upstream's own r4d_shapes.cpp, compiled into this library.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_plugin.h"  // R4D_I8_GROUP and upstream R4D_PRIO_ONLY

// The included upstream r4d_emit.h expects these optional dispatch log slots.
// No recording is enabled for this override; keep them local to this .so.
__attribute__((visibility("hidden"))) const void** r4d_dispatch_log = nullptr;
__attribute__((visibility("hidden"))) int r4d_dispatch_cap = 0;
__attribute__((visibility("hidden"))) int r4d_dispatch_n = 0;

extern "C" int r4d_quant_act_fp8_bc(const RadArgs*, RadStream);

namespace {

// Match rad0046 exactly; no new geometry bound or format.
const RadConstraint kHadConstraints[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRow = {
    "had_quant_act_fp8_bc", "had_quant_act_fp8", "quant",
    "128-wide Hadamard followed by symmetric E4M3 quantisation",
    "n a multiple of 128, group 128",
    "bf16 input, row-major E4M3 codes and f32 scales",
    RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
    kHadConstraints, (int)(sizeof(kHadConstraints) / sizeof(kHadConstraints[0])),
    nullptr, 0, nullptr,
    nullptr, nullptr, r4d_quant_act_fp8_bc, nullptr, nullptr, nullptr,
    r4d_shape_quant_act_fp8, nullptr, nullptr, 0,
};

}  // namespace

// Only the standard plugin ABI is externally visible. The included upstream
// source's r4d_* entry points have hidden visibility at compile and link.
#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, BC_PLUGIN_NAME, "0.0.1",
        "BigCherry override row over pristine upstream code", BC_PLUGIN_ARCH,
    };
    return &info;
}
extern "C" int rad_kernel_schema_count(void) { return 0; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
extern "C" int rad_kernel_count(void) { return 1; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &kRow : nullptr; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int) { return 0; }
#pragma GCC visibility pop
