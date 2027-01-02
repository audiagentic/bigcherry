#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"
extern "C" int gen_rad_gemm_bf16_nt_bias(const RadArgs *, RadStream);
extern "C" int r3d_rad_gemm_nt_q_fp8(const RadArgs *, RadStream);
static const RadConstraint bias[] = {C_IN("dtype", "bf16"), C_EQ("K", 1536), C_DIV("N", 3072),
                                     C_GE("M", 1), C_LE("M", 16)};
static const RadConstraint head[] = {C_IN("dtype", "fp8a8"), C_EQ("group", 128), C_EQ("K", 3072),
                                     C_EQ("N", 60416), C_EQ("M", 2)};
static const RadKernelInfo rows[] = {
#ifdef BIAS
    ROW_DEV_NOTUNE("hy41_small_bias", "gemm_nt_bias", "gemm", "compact bias", "M<=16", "bf16", 100,
                   bias, gen_rad_gemm_bf16_nt_bias, nullptr, nullptr, nullptr, nullptr),
#endif
#ifdef HEAD
    ROW_DEV_NOTUNE(
        "hy41_head_pair", "gemm_nt_q", "gemm", "paired draft", "M=2", "fp8a8", 100, head,
        r3d_rad_gemm_nt_q_fp8, [](const RadArgs *) -> int64_t { return 8LL * 2 * 60416 * 4; }, nullptr,
        nullptr, nullptr),
#endif
};
static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libhyfast_gfx11", "0.1.0", "Hy41 lab",
                                   "gfx1100"};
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
