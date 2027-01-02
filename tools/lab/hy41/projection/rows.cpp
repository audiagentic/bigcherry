#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"
#include "r4d_fp8_layout.cpp"
#include <cstdio>

// Private copy of the upstream kernel object. Its wave selector and
// recording hooks are local to this DSO. All three rows use the same MW.
const void** r4d_dispatch_log;
int r4d_dispatch_n, r4d_dispatch_cap;
extern "C" void r4d_gemm_fp8a8_pin_mw(int);

template<int N, int K>
static int launch(const RadArgs* a, RadStream stream) {
    static const bool configured = [] {
        r4d_gemm_fp8a8_pin_mw(16);
        std::fprintf(stderr, "HY01 projection MW16 N=%d K=%d\n", N, K);
        return true;
    }();
    (void)configured;
    return r4d_rad_gemm_fp8a8_m16(a, stream);
}

#define SHAPE(n,k) {C_IN("dtype","fp8a8"), C_EQ("group",128), C_EQ("N",n), C_EQ("K",k), C_GE("M",1), C_LE("M",8)}
static const RadConstraint window_gate[] = SHAPE(16384,3072);
static const RadConstraint full_gate[] = SHAPE(8192,3072);
static const RadConstraint full_output[] = SHAPE(3072,8192);
#define PROJECTION(key,n,k) \
    ROW_DEV_NOTUNE("hy41_" #key, "gemm_nt_q", "gemm", "narrow projection", "M<=8", "fp8a8", 100, \
        key, (launch<n,k>), r4d_rad_gemm_fp8a8_m16_scratch, r4d_rad_layout_fp8_block, \
        r4d_rad_relayout_fp8_block, nullptr, r4d_rad_unrelayout_fp8_block)
static const RadKernelInfo rows[] = {
    PROJECTION(window_gate,16384,3072),
    PROJECTION(full_gate,8192,3072),
    PROJECTION(full_output,3072,8192),
};
static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libhyproj", "0.1.0", "Hy41 lab",
                                   "gfx1201"};
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo *rad_plugin_info() { return &info; }
extern "C" int rad_plugin_uses_generic() { return 1; }
extern "C" int rad_kernel_count() { return NELEM(rows); }
extern "C" const RadKernelInfo *rad_kernel_at(int i) {
    return i >= 0 && i < NELEM(rows) ? rows + i : nullptr;
}
static const RadKernelSchemaSubset &schemas() {
    static const auto s = rad_build_kernel_schema_subset(rows, NELEM(rows));
    return s;
}
extern "C" int rad_kernel_schema_count() { return schemas().count; }
extern "C" const RadOpSchema *rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
