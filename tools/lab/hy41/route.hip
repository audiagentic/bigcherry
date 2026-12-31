// Gate the overlap before a second local sort. Leave the global top-k scores alone.
#include <hip/hip_runtime.h>
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_args.h"
#include "route.h"

namespace {
__global__ void filter(int* ids, const int* positions, int rank, int cut, int n, bool scalar) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && hyroute::owner(ids[i], positions[scalar ? 0 : i/16], cut) != rank) ids[i] = -1;
}
int launch(const RadArgs* a, RadStream stream) {
    if (!a || !stream || a->n_t != 2) return RAD_E_INVAL;
    const auto& ids = a->t[0];
    const auto& pos = a->t[1];
    const auto rank = r4d_geti_or(a, "owner_rank", -1);
    const auto cut = r4d_geti_or(a, "switch_at", -1);
    const auto rows = ids.shape[0];  // M is the band ceiling, not the active batch.
    if (rank < 0 || rank >= 3 || rows <= 0 || rows > 512 || cut < 0 || cut > 1048576 ||
        !ids.data || !pos.data || ids.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        ids.rank != 2 || ids.shape[1] != 16 ||
        pos.rank != 1 || (pos.shape[0] != 1 && pos.shape[0] != rows)) return RAD_E_SHAPE;
    hipLaunchKernelGGL(filter, dim3((rows*16+127)/128), dim3(128), 0, (hipStream_t)stream,
                       (int*)ids.data, (const int*)pos.data, (int)rank, (int)cut, int(rows*16), pos.shape[0] == 1);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
const RadParamSpec params[] = {
    {"M", RAD_P_INT, RAD_REQUIRED}, {"owner_rank", RAD_P_INT, RAD_REQUIRED},
    {"switch_at", RAD_P_INT, RAD_REQUIRED}
};
const RadOperandSpec operands[] = {{"ids",RAD_OPD_INOUT,0},{"positions",RAD_OPD_IN,0}};
const RadOpSchema schema = {"hy41_owner", params, 3, operands, 2, "Keep only this rank's routed experts"};
const RadKernelInfo row = [] {
    RadKernelInfo k{};
    k.name = "hy41_owner_filter";
    k.op = "hy41_owner";
    k.family = "moe";
    k.shape = "M x 16";
    k.computes = "Position or held KV ownership";
    k.dtypes = "i32";
    k.domain = RAD_DOMAIN_DEVICE;
    k.priority = 1000;
    k.launch = launch;
    return k;
}();
}
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, HY_NAME, "0.1.0", "Hy4.1 shared routes", HY_ARCH};
    return &info;
}
extern "C" int rad_kernel_count() { return 1; }
extern "C" int rad_kernel_schema_count() { return 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i==0 ? &schema : nullptr; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i==0 ? &row : nullptr; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
