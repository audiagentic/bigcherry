#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include <vector>

int bc_ds41_row_count();
const RadKernelInfo* bc_ds41_row_at(int);
int bc_ds41_owns(const RadKernelInfo*);
int bc_packed_row_count();
const RadKernelInfo* bc_packed_row_at(int);
int bc_packed_owns(const RadKernelInfo*);
int bc_packed_chain(const RadKernelInfo*);
namespace {
/* gemm_nt_q_multi at IQ8R's group (bc_i8a8_multi_wide.h): the q/gate, k and v projections of one attention layer in one launch. */
const RadConstraint kIq8rMulti[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CDIV("K", 256), RAD_CDIV("N0", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};

constexpr RadKernelInfo row(const char* name, const char* op, const char* comp, const char* shape, const char* dtype, int prio,
                            const RadConstraint* cons, int n_cons, RadLaunchFn launch, RadScratchFn scratch, RadLayoutFn layout,
                            RadRelayoutFn relayout, RadUnrelayoutFn unrelayout) {
    return {name, op, "gemm", comp, shape, dtype, RAD_DOMAIN_DEVICE, prio, cons, n_cons, nullptr, 0, nullptr,
            nullptr, nullptr, launch, scratch, layout, relayout, nullptr, unrelayout, nullptr, 0};
}

extern "C" int bc_rad_gemm_iq8r_multi(const RadArgs*, RadStream);

extern "C" int bc_rad_gemm_iq8r_m16(const RadArgs*, RadStream);

const RadConstraint narrowShape[] = {
    RAD_CGE("M", 33), RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};
const RadKernelInfo narrow = row("gemm_iq8r_nt_m16_native", "gemm_nt_q",
        "Native four-wave IQ8R with LDS weight exchange", "33 <= M <= 64, K divisible by 256 and N by 16",
        "i8 A with f32 scales, rotated i8 W with bf16 scales, bf16 C", R4D_PRIO_GEMM_I8_M16 + 1,
        narrowShape, (int)(sizeof(narrowShape) / sizeof(narrowShape[0])), bc_rad_gemm_iq8r_m16, r4d_rad_gemm_i8a8_m16_scratch,
        r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block);

const RadConstraint twoTileShape[] = {
    RAD_CGE("M", 17), RAD_CLE("M", 32), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};
const RadKernelInfo twoTile = row("gemm_iq8r_nt_m16_two", "gemm_nt_q",
        "Native four-wave IQ8R with LDS weight exchange", "17 <= M <= 32, K divisible by 256 and N by 16",
        "i8 A with f32 scales, rotated i8 W with bf16 scales, bf16 C", R4D_PRIO_GEMM_I8_M16 + 1,
        twoTileShape, (int)(sizeof(twoTileShape) / sizeof(twoTileShape[0])), bc_rad_gemm_iq8r_m16, r4d_rad_gemm_i8a8_m16_scratch,
        r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block);

const RadKernelInfo wide = row("gemm_iq8r_multi_m16_bc", "gemm_nt_q_multi",
        "up to five gemm_iq8r_nt_m16 K-parallel tiles in one launch, a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes at IQ8R's group",
        "M <= 16; K a multiple of 256; each N a multiple of 16; every y 16-byte aligned", "gemm_iq8r_nt_m16's: i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
        R4D_PRIO_ONLY, kIq8rMulti, (int)(sizeof(kIq8rMulti) / sizeof(kIq8rMulti[0])), bc_rad_gemm_iq8r_multi, nullptr,
        r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, r4d_rad_unrelayout_i8_multi);
}

#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-exp", "0.0.1",
        "Experimental RDNA3 kernels", "gfx1100",
    };
    return &info;
}

extern "C" int rad_kernel_count() { return 3 + bc_ds41_row_count() + bc_packed_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i == 0) return &wide;
    if (i == rad_kernel_count() - 2) return &narrow;
    if (i == rad_kernel_count() - 1) return &twoTile;
    if (i < 0) return nullptr;
    const int ds41 = bc_ds41_row_count();
    if (i > ds41) return bc_packed_row_at(i - 1 - ds41);
    return bc_ds41_row_at(i - 1);
}
extern "C" int rad_kernel_concurrent(int i) {
    const auto* k = rad_kernel_at(i);
    return k && (k == &wide || k == &narrow || k == &twoTile || bc_ds41_owns(k) || bc_packed_owns(k));
}
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int i) { const auto* k = rad_kernel_at(i); return (k == &wide || k == &twoTile) ? 2 : k ? bc_packed_chain(k) : 0; }
extern "C" int rad_plugin_uses_generic() { return 1; }

static const RadKernelSchemaSubset& schemas() {
    static const auto subset = [] {
        std::vector<RadKernelInfo> rows;
        for (int i = 0; i < rad_kernel_count(); ++i) rows.push_back(*rad_kernel_at(i));
        return rad_build_kernel_schema_subset(rows.data(), static_cast<int>(rows.size()));
    }();
    return subset;
}
extern "C" int rad_kernel_schema_count() { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
#pragma GCC visibility pop
