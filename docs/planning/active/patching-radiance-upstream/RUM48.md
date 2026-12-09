---
id: RUM48
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-09T10:59:18.498524+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: M
priority: P1
---

# Find and patch the Radiance 2.7.0 gfx1100 decode slowdown (about 1%, gdn recurrent update +7%)

## Description

Upstream 2.7.0 slows gfx1100 decode by 0.7 to 1.1 percent (ABBA with dispatch stamps on Qwen4 over two XTX, same 864-record decode tape; pass span 9492/9525 us on 2.6.0 against 9599/9589 us; gaps unchanged). The extra time is spread over memory-bound kernels: gdn_recurrent_update +7%, ar_hc_write +4%, hc_read_g_down +3.9%, hc_up_w +2.8%, gemm_i8_kpar +1.6%. The owner wants the upstream cause identified and patched as its own activity (accepting the loss for the bump is only a stopgap). Evidence: docs/evidence/2026-12-09-radiance-270-bump. Our own gfx11 sources have no kernel-body change in the bump.

## Steps

1. Resource records, card-free (done once, 2026-12-09): compiled gfx1100 code objects of libr3d and libr3d-bc from 2060.8.3 and 2070.0.0 compared per kernel. 5264 kernels common, 259 changed, mostly 1 to 3 scalar registers. Real change: r4d_gdn_recurrent_update_kernel variants in libr3d-bc (the ones with the second template flag set) have more vector spills in 2.7.0, up to double (13 to 20, 16 to 28, 20 to 27, 22 to 36); vgpr counts barely move. That fits the +7% on gdn. hc_read_g_down, hc_up_w, ar_hc_write and gemm_i8_kpar show no vgpr or spill change, so their +1.6 to 4% is not register pressure. The moe kernels' kernarg size grew by 32 bytes (chain operand struct). 2. Find the upstream hunk behind the gdn spill growth (libr4d gdn kernel and shared headers r4d_chain.h, r4d_args.h, r4d_fwht.h between v2.6.0 63965a4e and v2.7.0 d6be929d; a GPT source review of these files was requested). 3. Test the hypothesis with rad-kbench or the unit harness replay of the gdn row old against new library: if the row alone is +7%, fix it. 4. Fix as our own libr3d-bc row (listed ahead of upstream, unchanged upstream text) or a minimal patch carried to upstream, whichever is slimmer; no edit of vendor text. 5. For the other kernels, check ISA and memory-access differences (load width, alignment, extra operand loads) in the changed hunks, and the clock/power state of both runs. 6. Verify with the same ABBA dispatch-stamp run.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free resource record diff (done); row replay old against new; one ABBA dispatch-stamp run on the Qwen4 XTX pair under a short lease.

## Effort & Risk



## Standards



## Acceptance Criteria

The cause of each of the five kernel slowdowns is named (or shown not to be code); the gdn row is restored to its 2.6.0 time or better; the pass span on the same tape is back within 0.3 percent of 2.6.0; evidence recorded.

## Notes

Source for the resource scan: scratch extraction from copies of the two releases' libr3d and libr3d-bc, never from the installed tree. Related RUM17, RCS29, KAB08.

## Change Log

- 2026-12-09T10:59:18.498524+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T10:59:38.047080+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
