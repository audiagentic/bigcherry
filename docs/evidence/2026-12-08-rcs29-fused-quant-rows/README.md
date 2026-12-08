# RCS29 S10: the fused gate / norm quantiser rows from libr3d-bc

Seven rows move from libr3 to libr3d-bc: `gate_quant_fp8`, `gated_quant_fp8`, `gate_had_quant_i8g`, `gate_had_quant_iq8r`, `gated_had_quant_i8g`, `gated_had_quant_iq8r` and `rmsnorm_had_quant_iq8r`.
Launchers are libr4d's, from unit `r4d_fused_quant` (built in `units/fused_quant.hip` through the shim headers). Constraints, priority (R4D_PRIO_ONLY, equal to libr3's twin), strings, operand
shapes and the fusion hooks of the two fp8 rows (`r4d_fuse_gate_quant_fp8`, `r4d_fuse_gated_quant_fp8`) are libr4d's; no row has a scratch hook, tunable or layout hook. Concurrent 1; chain 2 for the five
int8 rows (libr4d's chain list), 0 for the fp8 rows.

## The one rewrite block (for review)

`native/r4d_fused_quant.hip.rw`: one line. The unit also holds the all-reduce quantiser kernels, which end a peer store with the gfx12 instruction `s_wait_storecnt`; gfx1100 cannot assemble it
("instruction not supported on this GPU", checked), so the unit does not build unchanged. The block turns it into `s_waitcnt_vscnt null, 0x0`, the same counter, which is exactly libr3's rule for the same line
(`libr3/rewrites.txt`; a test pins the two as equal). The seven rows run none of those kernels. It is residue with an exit: RUM42, upstream guards the wait by architecture.

## Evidence

- Device code: `unit_asm_compare.py` of libr3's `r4d_fused_quant` against `units/fused_quant.hip`: identical device assembly (680,827 lines, after normalising the per-module cuid symbol). Class A for the whole unit, so every kernel behind the rows matches.
- Row table field for field against libr4d after macro expansion (`test_fused_quant_rows_in_libr3d_bc`, fixture `libr4d_fused_quant_rows.json`; mutation checks for every field class incl. the group-width constants and both fusion hooks).
- Built plugin (scratch build of this branch): priority, concurrent, chain and collective like the libr3 rows; all-rows compare against libr3.so (73 moved rows).
- Reach: Qwen4 selects the int8 forms (the Qwen4 graph has gated_had_quant and had_quant rows; the fp8 forms are not selected there); the selected row per op and band is captured in the stacked ABBA.
