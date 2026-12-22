# GLM11: exact native form for the h128 gqa-8 int8 global prefill row

Date: 2026-12-22 (AEDT). Row `attn_prefill_h128_gqa8_i8_bc` (Muse Glimmer's global layers on an eight-query-head rank of a
three-rank split). Change: `BC_G8_NATIVE_LAUNCH` on the `attn_h128_gqa8` unit, so it takes the launch block GLM11 step 1 gave
gqa-16. Card run by the lead on one 7900 XTX: unit byte harness `libr3d-bc/harness/attn_bytes.cpp`, installed 2110.12.0
plugin (old) against this build (new). Scripts and logs: `<dev-root>/tmp/bigcherry/glm11/gqa8/`.

## Bytes

Eight cases each (q_len 16, 37, 1373, 2048; contexts 64 to 131072), all identical: old vs new; old vs new launched with
the native setting off (shim path); decode gqa-8 control old vs new; prefill gqa-16 control old vs new. Error against the
double-precision reference is therefore unchanged (rel_l2 about 1.8e-3).

## Time, median of the harness, ms (old to new)

| q_len | context | old | new |
|---|---|---|---|
| 16 | 4096 | 1.195 | 0.630 |
| 1373 | 1373 | 0.870 | 0.446 |
| 1373 | 32768 | 10.223 | 4.646 |
| 2048 | 2048 | 1.095 | 0.659 |
| 2048 | 32768 | 10.691 | 4.915 |
| 2048 | 131072 | 38.952 | 19.170 |

## Resources (code object notes, gfx1100)

The native int8 instantiation: 222 VGPR, 48 SGPR, 0 VGPR spills, 0 SGPR spills, 27392 bytes LDS, no scratch. The shim int8
instantiations it replaces at run time (192 and 232 VGPR, 65 SGPR, no spills) stay in the unit for `attn_native` off.

## Not covered

The bf16-KV row, the gqa-8 decode rows (the launch block covers prefill only) and `attn_prefill_h128_gqa8w` (a different
kernel file) are unchanged. No engine run is claimed here: the three-card check is queued separately.
