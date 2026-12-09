# rad0108_gdn_update_scalar_bound_fused_norm

**Status:** untested
**Plan item:** RUM48

## Summary

Takes rad0107's scalar anchor bound only in the gdn recurrent update variants with the norm and the conv fused in, the ones that spill on gfx1100; the other variants keep the 2.7.0 vector bound.

## Detail

rad0107 removed vector spills but, on variants that never spill, added registers (up to +35 VGPRs) and slowed the 48-head kbench row at q_len 1 to 8 by 11 to 26 percent (docs/evidence/2026-12-10-kab08-bc-plugin-ab). The per-variant records show every spilling variant has NORM != 0 and CV != 0.
