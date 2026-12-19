# rad0108_gdn_update_scalar_bound_fused_norm

## Summary

Takes rad0107's scalar anchor bound only in the gdn recurrent update variants with the norm and the conv fused in, the ones that spill on gfx1100; the other variants keep the 2.7.0 vector bound.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen4 libr3d-bc gdn recurrent update, gfx1100 (one 7900 XTX), rad-kbench fixture rows of the op (k128 v128, 48 value heads, anchor state) and the 248 compiled variants' resource records
Mechanics: patch-lint clean; patch-package tests and the unit-ownership tests pass; the whole libr3d-bc plugin built from the composed source (bc_plugin_ab.py) and compared with a lane build from before rad0107: 3,148 kernels unchanged, 80 changed, all gdn recurrent update variants; vector spills 1256 to 892 (the same 892 as rad0107), VGPR sum 59,712 to 59,680 (rad0107: 59,836).
Activation: the scalar bound stays in the variants with the norm and the conv fused (anchor form), the only variants that spill; the others, 44 fewer changed kernels than rad0107, return to the 2.7.0 vector bound.
Identity: no output-affecting code changed; rad-kbench correctness on both sides, verdict ok and equal rel_l2 on every case of gdn_recurrent_update (15) and the control gdn_chunk_scan (30).
A/B: kbench_ab timing, candidate over reference at q_len 1, 2, 4, 8, 16 on the 48-head row: 1.05, 1.04, 0.99, 0.94, 1.01 (rad0107 alone: 1.14 to 1.26 at q_len 1 to 8); control op 0.98 to 1.03. The Qwen4 decode gain of rad0107 is carried by the spilling variants, whose compiled code is unchanged here (equal spill sum); no decode run repeated. See docs/evidence/2026-12-10-kab08-bc-plugin-ab/README.md.
