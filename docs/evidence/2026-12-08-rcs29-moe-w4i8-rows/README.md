# RCS29 S07c: int8 routed-experts rows in libr3d-bc

Model: none (build and asm comparison only; no served row reaches these rows, Flash-Next tp2 configs list libr3 only)
A: libr3's rewritten r4d_moe unit, gfx1100 device asm, <work-root>/builds (pinned libr4d source)
B: libr3d-bc's unit: libr4d's r4d_moe.hip through the shim plus the one block of native/r4d_moe.hip.rw

Compared per kernel (185 each, normalised labels/cuid): body, kernel descriptor (VGPR/SGPR, scratch, LDS size, launch bounds) and metadata.

| | kernels | identical | differ |
|---|---|---|---|
| body | 185 | 170 | 15 |
| descriptor | 185 | 170 | 15 |
| metadata | 185 | 170 | 15 |

All 15 differing kernels are W4=2, I8=false (13 moe_gemm_q_kernel, 2 moe_down_dec_kernel): the E4M3 native form changed by libr3's other seven blocks, selected by no shipped config. Every I8=true kernel (all int8 instantiations) is identical, resource usage included.

The block enlarges only the allocation extent of the activation tile in shared memory (stage8_store / frag still address with lds_pitch). Replacing it by a macro on lds_pitch is not possible: it also enlarges the weight tile and the kernel fails to compile (85,248 bytes of local memory, limit 65,536). Measured value of keeping it: Flash-Next gate_up projections 1.8 to 2.5 percent faster per call (docs/evidence/2026-12-07-rcs29-moe-w4i8-ab). Exit: a plugin-overridable activation allocation extent in the unit (RUM42 step 1).
