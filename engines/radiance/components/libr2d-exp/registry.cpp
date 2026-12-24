// KSR11: the experimental RDNA2 plugin. The rows of mxfp4_rows.h serve NemoChonk's expert format on a gfx1030 remote-MoE helper;
// the row of moe_iqr_bounded.h serves IQR experts there (KSR12).
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r4d_plugin.h"
#include "mxfp4_rows.h"
#include "moe_iqr_bounded.h"

#include <vector>

// The included upstream r4d_emit.h expects these optional dispatch log slots; nothing records into them here.
__attribute__((visibility("hidden"))) const void** r4d_dispatch_log = nullptr;
__attribute__((visibility("hidden"))) int r4d_dispatch_cap = 0;
__attribute__((visibility("hidden"))) int r4d_dispatch_n = 0;

#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr2d-exp", "0.0.1",
        "Experimental RDNA2 kernels", "gfx1030",
    };
    return &info;
}
static const std::vector<RadKernelInfo>& all_rows() {
    static const std::vector<RadKernelInfo> rows = [] {
        std::vector<RadKernelInfo> v(mx_rows::rows, mx_rows::rows + mx_rows::count);
        v.insert(v.end(), iqr_rows::rows, iqr_rows::rows + iqr_rows::count);
        return v;
    }();
    return rows;
}
static const RadKernelSchemaSubset& schemas() {
    static const RadKernelSchemaSubset sub = rad_build_kernel_schema_subset(all_rows().data(), static_cast<int>(all_rows().size()));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr; }
extern "C" int rad_kernel_count(void) { return static_cast<int>(all_rows().size()); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i >= 0 && i < rad_kernel_count() ? &all_rows()[i] : nullptr; }
// Off the concurrent and chained paths during qualification.
extern "C" int rad_kernel_concurrent(int) { return 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int) { return 0; }
#pragma GCC visibility pop
