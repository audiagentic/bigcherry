// libr4d's r4d_cfg_gemm, which cfg_for (r4d_gemm_args.h) reaches from r4d_moe.hip's router launcher. libr4d defines it in r4d_rows.cpp, the whole row
// table, which this plugin does not build. Same resolution as there (tune_i): a parameter the caller supplies (the core's tuned point, rad-kbench, a
// selftest) wins; an absent one takes the default of libr4d's tGemmSkinny table (wv 1, sk 0 = the shape's ladder, mb 0 = every row tile, npw 1,
// nt 1). Those defaults are pinned against r4d_rows.cpp by tools/tests/release/test_moe_w4i8_in_libr3d_bc.py, which also runs this function with and
// without supplied parameters.
#include "rad_abi.h"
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
