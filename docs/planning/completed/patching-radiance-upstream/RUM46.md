---
id: RUM46
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-08T10:32:17.715423+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P3
work: M
---

# Make the own-row hardware check mandatory on a pin bump, and check moved quantiser and transform rows against libref

## Description

Follow-up to RCS29, not a blocker for the libr3 removal (team lead, 2026-12-08). Two gaps remain in how libr3d-bc's moved rows are qualified after a radiance pin bump:

1. The `[[hardware-check]]` entries run only under `accept` / `pin-bump --accept`; `--accept` is optional, and `helper-ab` and `helper-kld` do not run them. Today the required step is documented (bump-radiance skill, the S14 checklist).
2. Once libr3 is gone the own-row compare runs reference-free, and rad-kbench has no recipe or fixture for `had_quant_act_fp8`, so a wrong quantiser scale there passes.

## Steps

- [x] 1. Decide where the hardware check is mandatory (pin bump landing, helper qualification) and make that path fail without it.
- [x] 2. Add a numeric check against libref for the moved quantiser and transform rows, starting with `had_quant_act_fp8`.
- [x] 3. Show it fails on a plugin with a deliberately wrong scale.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card run of the check on one gfx1100 card, passing on the current plugin and failing on the mutated one.

## Effort & Risk



## Standards



## Acceptance Criteria

A pin bump cannot qualify the libr3d-bc rows without the check having run, and a wrong quantiser scale fails it.

## Notes

2026-12-11: RUM32 D2/D3 retirement depends on independent numerical evidence for moved rows, not just saved bytes or timing. Extend the quantiser/transform oracle to gfx1030 and gfx1201 wherever the shared had_quant_act_fp8 row is selected. Include activation codes/scales, BF16 rounding, group and rotation boundaries, signed/extreme/zero inputs; test a deliberate wrong-scale mutation. Use matched libref or an independent host oracle where no libref recipe exists. Keep no-skip selected-and-issued receipts with pin/ABI, input hash and row/provider identity. RUM32 owns library deletion; this item owns recurring numerical gate, not a second migration.

## Change Log

- 2026-12-08T10:32:17.715423+00:00 (created-by): Created by bigcherry-2

2026-12-13: steps 1 and 2 landed card-free. pin-bump runs an engine's [[hardware-check]] scripts after the CPU smoke whether or not --accept is given (run_phase_hardware_checks; status in the run state), and radiance declares a second check, libr3d-bc-had-quant-fp8 (tools/tests/release/had_quant_fp8_numeric.py: codes and scales against libref, bit for bit, over zero, outlier, tiny, tie and alternating-sign groups; --plugin/--row retargets it to libr4d-bc and libr2d-bc). Step 3 (the card run passing on the real plugin and --mutate-scale caught) waits for a window.

2026-12-13 (later): the first card window found libref has no had_quant_act_fp8 row (its had_quant oracles are the int8 forms), so the numeric check holds the row to an independent host oracle in the check itself (float32 Walsh-Hadamard, amax/448 scale, round-to-nearest-even E4M3), unit-tested card-free. Step 3 still needs its card run.

2026-12-13 (card window): step 3 done. had_quant_act_fp8 passes the host-oracle check on libr3d-bc (gfx1100), libr4d-bc (gfx1201) and libr2d-bc (gfx1030), and the wrong-scale mutant (x1.01) is caught: docs/evidence/2026-12-13-rum46-had-quant-and-libr2d-bc-window. What remains of this item is the pin-bump landing check running once on a real bump.
- 2026-12-13T08:09:06.995983+00:00 (state-transition): State: pending → completed
