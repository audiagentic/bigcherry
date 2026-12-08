// The tunable tables of the MXFP4 GEMM rows, libr4d's tGemmMxfp4Decode / tGemmMxfp4Tiled (r4d_rows.cpp), shared by the row table (wfmt_rows.cpp) and the
// launch-configuration readers (r4d_cfg.cpp). Pinned against r4d_rows.cpp by tools/tests/release/test_wfmt_rows_in_libr3d_bc.py.
#pragma once
#include <stdint.h>
#include "rad_abi.h"

static const int64_t kMxDecKs[] = { 0, 1, 2, 4, 8, 16 };
static const int64_t kMxDecBk[] = { 0, 64, 128 };
static const int64_t kMxDecNt[] = { 0, 1, 2 };
static const int64_t kMxTn[] = { 0, 2, 4 };
static const RadTunable tGemmMxfp4Decode[] = {
  { "ks", kMxDecKs, (int)(sizeof(kMxDecKs) / sizeof(kMxDecKs[0])), 0, "split-K workgroups a column block. 0 = the fill rule" },
  { "bk", kMxDecBk, (int)(sizeof(kMxDecBk) / sizeof(kMxDecBk[0])), 0, "K slab in bytes. 0 = 128, or 64 for a wide unsplit DTM 4" },
  { "nt", kMxDecNt, (int)(sizeof(kMxDecNt) / sizeof(kMxDecNt[0])), 0, "weight loads: 1 non-temporal, 2 plain. 0 = by weight size" },
};
static const RadTunable tGemmMxfp4Tiled[] = {
  { "tn", kMxTn, (int)(sizeof(kMxTn) / sizeof(kMxTn[0])), 0,
    "16-column fragments per wave: 2 = 256x64 block, 4 = 256x128. 0 = TN 4 from M >= 2048" },
};
