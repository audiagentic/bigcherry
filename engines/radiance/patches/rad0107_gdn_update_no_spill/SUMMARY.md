# rad0107_gdn_update_no_spill

**Status:** validated
**Plan item:** RUM48

## Summary

Keeps the gdn recurrent update kernel from spilling to slower memory, by checking its early bound on wave-uniform copies in the variants that would spill.

## Outcome

The composed source is byte-identical to the two patches it replaces (rad0107 and rad0108). Used by: libr3d-bc builds for gfx11. Removable when upstream's bound no longer costs spills.

## Detail

Evidence and figures: docs/evidence/2026-12-10-kab08-bc-plugin-ab. Vector spills over the 248 variants: 1256 without the patch, 892 with it.
