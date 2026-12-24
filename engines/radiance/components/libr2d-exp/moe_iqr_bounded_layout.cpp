// KSR12: the layout hook of moe_gemm_iqr_bounded_bc. Upstream's libr2d compiles the shared IQR layout code without the
// vector and threaded path (about 55 s to prepare 1.9 GB of experts on the helper, against 1 s with it). libr4d compiles
// the same code with it, and its stored bytes and dtype words are the same, so this row takes libr4d's hooks. libr4d
// accepts every IQR form, while the RDNA2 kernel is compiled for six: a form outside r2d_iqr::moe_built is refused here,
// at selection, as upstream's hook refuses it.
#include "r4d_plugin.h"
#include "libr2d/r2d_iqr.h"
#include "moe_iqr_bounded.h"

extern "C" int bc_layout_moe_iqr_bounded(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n, RadLayout* out) {
    const int rc = r4d_rad_layout_moe_iqr(p, n_p, operand, enc, sel, planes, n, out);
    if (rc != RAD_OK) return rc;
    return r2d_iqr::moe_built(out->dtype & rad_gpu_iqr::kWordMask) ? RAD_OK : RAD_E_DTYPE;
}
