// libr4d's launch-configuration hooks that the units built here call and libr4d defines in r4d_rows.cpp, the whole row table, which this plugin does not
// build: r4d_cfg_gemm (cfg_for in r4d_gemm_args.h, from r4d_moe.hip's router launcher) and r4d_cfg_split (split_of in r4d_attn_args.h, from the paged
// attention unit's split count). Same resolution as there (tune_i): a parameter the caller supplies (the core's tuned point, rad-kbench, a selftest)
// wins; an absent one takes the default of libr4d's tunable table: tGemmSkinny (wv 1, sk 0 = the shape's ladder, mb 0 = every row tile, npw 1, nt 1) and
// tAttnSplit (splits 0 = libr4d's split law). The defaults are pinned against r4d_rows.cpp by tools/tests/release/test_moe_w4i8_in_libr3d_bc.py, which
// also runs these functions with and without supplied parameters. Removal: RUM42 step 3.
#include "rad_abi.h"
#include <cstring>
#include "r4d_args.h"

extern "C" void r4d_cfg_gemm(const RadArgs* a, R4dGemmCfg* out) {
    auto key = [a](const char* k, long long deflt) {
        long long v = 0;
        return (int)(rad_args_geti(a, k, &v) ? v : deflt);
    };
    out->wv = key("wv", 1);
    out->sk = key("sk", 0);
    out->mb = key("mb", 0);
    out->npw = key("npw", 1);
    out->nt = key("nt", 1);
}

extern "C" void r4d_cfg_split(const RadArgs* a, R4dSplitCfg* out) {
    long long v = 0;
    out->splits = (int)(rad_args_geti(a, "splits", &v) ? v : 0);
}
