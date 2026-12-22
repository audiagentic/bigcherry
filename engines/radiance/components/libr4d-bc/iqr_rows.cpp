// BigCherry's owned IQR GEMM rows (RCS23): gemm_iqr_nt_m64, gemm_iqr_gated, gemm_iqr_tiled (bc_iqr_gemm*.hip), the fused single-band prefill tile
// included. One table, compiled into both override libraries: libr4d-bc serves it on gfx1201, libr3d-bc on gfx1100 (the unit's own __gfx1100__ forms).
// A row wins where its constraints and libr4d's IQR layout hook accept; anything else falls to the next row. The layout, relayout and fusion hooks are
// upstream's own host code (r4d_iqr_layout.cpp, r4d_fuse.cpp), compiled into each library, so the stored bytes are libr4d's. The 8-bit GEMM's split-K
// counter and narrow-tile geometry helpers the unit asks of the host are bc_8a8_host.cpp.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_plugin.h"   // the layout, relayout, shape and fusion hooks this plugin compiles itself (r4d_iqr_layout.cpp, r4d_shapes.cpp, r4d_fuse.cpp)

#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

extern "C" int bc_rad_gemm_iqr_m64(const RadArgs* a, RadStream s);        // bc_iqr_gemm*.hip
extern "C" int64_t bc_rad_gemm_iqr_m64_scratch(const RadArgs* a);
extern "C" int bc_rad_gemm_iqr_gated(const RadArgs* a, RadStream s);
extern "C" int64_t bc_rad_gemm_iqr_gated_scratch(const RadArgs* a);
extern "C" int bc_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s);
extern "C" int64_t bc_rad_gemm_iqr_tiled_scratch(const RadArgs* a);

/* What the owned GEMM source asks of the host (bc_iqr_gemm.hip declares them; bc_8a8_host.cpp defines the 8-bit GEMM's split-K counter and
 * narrow-tile geometry): and the card family, from the device the call runs on. */
bool bc_card_is_gfx11();
namespace {
int card_family();
}
bool bc_card_is_gfx11() { return card_family() == 11; }

namespace {

/* The architecture of the card this call runs on: "gfx12*" is RDNA4, "gfx11*" RDNA3; cached per device. */
int card_family() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    static std::mutex m;
    static std::map<int, int> family;
    std::lock_guard<std::mutex> lock(m);
    auto it = family.find(dev);
    if (it == family.end()) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) return 0;
        it = family.emplace(dev, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 12 : std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 11 : 0).first;
    }
    return it->second;
}

/* The layout hooks are libr4d's own host code (r4d_iqr_layout.cpp), compiled here. */
int relayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                  void* dst, int64_t dst_bytes) {
    return r4d_rad_relayout_iqr(p, n_p, op, e, sel, pl, n_pl, dst, dst_bytes);
}
int unrelayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const void* src, int64_t src_bytes,
                    const RadTensor* pl, int n_pl) {
    return r4d_rad_unrelayout_iqr(p, n_p, op, e, sel, src, src_bytes, pl, n_pl);
}
/* The base's fusion claim for the gated row (a chain of two rows: the GEMM, then the rotating quantiser). */
int fuse_gated(const RadParam* p, int n_p, uint64_t present, int step, RadFuseStep* out) {
    return r4d_fuse_gemm_nt_q_gated_iqr(p, n_p, present, step, out);
}

/* The base's gemm_iqr_* constraints (R4D_FP8_BLOCK is 128). */
const RadConstraint kGemmM64[] = { RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", 128),
                                   RAD_CIN("dtype", "i8a8 i8a8h") };
const RadConstraint kGemmGated[] = { RAD_CLE("M", 16), RAD_CDIV("K", 256), RAD_CDIV("N", 256), RAD_CEQ("group", 128),
                                     RAD_CIN("dtype", "i8a8h"), RAD_CIN("act", "silu") };
const RadConstraint kGemmTiled[] = { RAD_CDIV("K", 256), RAD_CDIV("N", 128), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8 i8a8h") };
const RadKernelInfo kRows[] = {
    /* The base rows' relative order is kept (m64 60, tiled 40, the gated fold on its own op): +30 each. */
    { "bc_gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
      "gemm_i8a8_nt_m16 over an IQR weight kept at its codes' width, the 16- and 64-token tiles (RCS23 S3c): libr4d's computation "
      "and stored form, libr3's gfx11 forms under __gfx1100__",
      "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run; otherwise as libr4d's gemm_iqr_nt_m64",
      "as libr4d's gemm_iqr_nt_m64, bit for bit",
      RAD_DOMAIN_DEVICE, 90, kGemmM64, (int)(sizeof(kGemmM64) / sizeof(kGemmM64[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_m64, bc_rad_gemm_iqr_m64_scratch, r4d_rad_layout_iqr, relayout_gemm,
      nullptr, unrelayout_gemm, nullptr },
    { "bc_gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
      "gemm_iqr_nt_m64's GEMV and 16-token tile over a gate_up weight with the gated rotate-and-quantise pass in the epilogue "
      "(RCS23 S3c)",
      "M <= 16; K a multiple of 256; N a multiple of 256; act silu; otherwise as libr4d's gemm_iqr_gated",
      "as libr4d's gemm_iqr_gated, byte-identical to gemm_iqr_nt_m64 followed by gated_had_quant_i8g",
      RAD_DOMAIN_DEVICE, 80, kGemmGated, (int)(sizeof(kGemmGated) / sizeof(kGemmGated[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_gated, bc_rad_gemm_iqr_gated_scratch, r4d_rad_layout_iqr,
      relayout_gemm, nullptr, unrelayout_gemm, fuse_gated },
    { "bc_gemm_iqr_tiled", "gemm_nt_q", "gemm",
      "the prefill GEMM over an IQR weight (RCS23 S3c): the single-band fused tile up to 128 rows, the decoded-plane route above",
      "any M; K a multiple of 256 and N of 128; otherwise as libr4d's gemm_iqr_tiled",
      "as libr4d's gemm_iqr_tiled, through the int8 prefill tile's arithmetic and output bytes",
      RAD_DOMAIN_DEVICE, 70, kGemmTiled, (int)(sizeof(kGemmTiled) / sizeof(kGemmTiled[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_tiled, bc_rad_gemm_iqr_tiled_scratch, r4d_rad_layout_iqr,
      relayout_gemm, nullptr, unrelayout_gemm, nullptr },
};

}  // namespace

int bc_iqr_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_iqr_row_at(int i) { return i >= 0 && i < bc_iqr_row_count() ? &kRows[i] : nullptr; }
