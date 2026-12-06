// Stage 1 is an inert, ABI-compatible component. It includes and links native
// IQ8R sources, but leaves selection entirely with libr3d until a qualified
// narrow-K row is added in stage 2.
#include "rad_abi.h"
#include "rad_abi_layout.h"

#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-bc", "0.0.1",
        "BigCherry RDNA3 IQ8R rows built from pristine native libr3d sources", "gfx1100",
    };
    return &info;
}
extern "C" int rad_kernel_schema_count(void) { return 0; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
extern "C" int rad_kernel_count(void) { return 0; }
extern "C" const RadKernelInfo* rad_kernel_at(int) { return nullptr; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int) { return 0; }
#pragma GCC visibility pop
