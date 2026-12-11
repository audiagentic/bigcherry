// DeepSeek-V4.1's element, sparse-attention and native-block GEMM rows for gfx1100 (RUM22): libr4d's own row text, not a copy. r4d_ds41_elem.inc and
// r4d_ds41_sparse.inc hold the constraints and the RadKernelInfo entries of those two units and are written to be included into a
// table (R4D_DS41_SPECS at file scope, R4D_DS41_ROWS inside the array); libr4d's r4d_rows.cpp includes them the same way. Including them
// here makes every descriptor field libr4d's by construction. Only the row names differ: ROW_DEV below appends "_bc", as the other
// rows of this plugin do. The launchers are the units' own, built in units/ds41_elem.hip and units/ds41_sparse.hip through the shim.
// Concurrent 1 is libr4d's answer for a row that touches only its operands and scratch; none of these launches is chained.
// tools/tests/release/test_ds41_rows_in_libr3d_bc.py pins the row names and the include structure.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

namespace {

#define R4D_HAVE_GGML 1  // the native-block rows (libquant sits beside libr4d in the source tree this plugin builds against)
#define R4D_DS41_SPECS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_SPECS

#undef ROW_DEV
#define ROW_DEV(name, op, fam, comp, shp, dt, prio, cons, ...)                                     \
    { (name "_bc"), (op), (fam), (comp), (shp), (dt), RAD_DOMAIN_DEVICE, (prio), ROW(cons), __VA_ARGS__ }

const RadKernelInfo kRows[] = {
#define R4D_DS41_ROWS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_ROWS
};

}  // namespace

int bc_ds41_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_ds41_row_at(int i) { return i >= 0 && i < bc_ds41_row_count() ? &kRows[i] : nullptr; }
int bc_ds41_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
