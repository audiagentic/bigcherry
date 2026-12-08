# RCS29 S11: the bf16 routed-experts rows from libr3d-bc

Four rows move from libr3 to libr3d-bc: `router_gemm_topk_scatter_bf16`, `moe_scatter_i32`, `moe_gemm_bf16` and `moe_gather_bf16`. Their launchers are libr4d's, in unit `r4d_moe`, which libr3d-bc
already builds as `units/moe.hip` (the unit the quantised-experts rows use), so the move adds a row table (`moe_bf16_rows.cpp`) and no unit, wrapper or rewrite. Priority is libr4d's
R4D_PRIO_ONLY, equal to libr3's twin. None has a tunable, layout or fusion hook; the router row has init / fini, the sort and gather rows a scratch hook. The router's K-split default is `r4d_cfg.cpp`'s
(pinned in S09's `test_dense_gdn_built_hooks`).

## Why this is class A although libr3 rewrites the unit

libr3 builds `r4d_moe` through `native/r4d_moe.hip.rw`: the w4nl64a8h gfx11 inner loops and `r3_moe_settings` (the form bits `native` / `fp16` / `ahalf` from the manifest snapshot, read only inside
the `moe_gemm_q` launch under `!I8 && W4 == 2`). libr3d-bc builds the same unit with ONE of those blocks (the activation-tile extent, RUM42). Whole-unit device assembly therefore differs, and what matters
is the kernels behind the four rows. Per kernel symbol (`unit_asm_compare.py --symbol`, new), libr3's `r4d_moe` against libr3d-bc's `units/moe.hip`, code and kernel descriptor (register and group-segment counts),
after normalising the cuid symbol and line tables:

| kernels | symbols | identical |
|---|---|---|
| `moe_gemm_bf16_kernel` | 10 | 10 |
| `gather_kernel`, `gather_wide_kernel`, `gather_inv_kernel`, `gather_scatter_kernel` | 6 | 6 |
| `scatter_hist`, `scatter_scan`, `scatter_place`, `scatter_small` | 8 | 8 |
| `router_topk_kernel`, `router_topk_scatter_kernel` | 8 | 8 |
| `router_gemm_topk_scatter_kernel` | 12 | 12 |
| negative control `moe_gemm_q_kernel` (quantised, rewritten) | 114 | 101 (13 differ, as expected) |

The bf16 rows read no `r3_moe_settings` field and do not use the activation tile the extent block resizes.

## Evidence

- Row table field for field against libr4d after macro expansion (`test_moe_bf16_rows_in_libr3d_bc`, fixture `libr4d_moe_bf16_rows.json`, mutation checks for every field class incl. init, fini, scratch, operand shape).
- Built plugin: priority, concurrent (1), chain (2 for the router, grouped GEMM and gather rows, which libr4d's chain list names; 0 for the sort) and collective (0) like the libr3 rows; the all-rows compare against libr3.so
  (`test_moved_rows_answer_like_the_reference_registry`, 70 moved rows).
- `test_unit_asm_compare_symbols` pins the per-symbol compare itself (line tables and cuid ignored, a differing kernel fails its pattern, a pattern matching nothing fails).
- Reach: Qwen4 (the only shipped config listing libr3d-bc) routes through these rows; the selected row per op and band is captured in the stacked ABBA, not per row.
