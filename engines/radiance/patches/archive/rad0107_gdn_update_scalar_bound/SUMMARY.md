# rad0107_gdn_update_scalar_bound

**Status:** validated
**Plan item:** RUM48

## Summary

Keeps the gdn recurrent update's early anchor bound (token count and accepted count) but checks it on wave-uniform scalar copies, which removes the vector spills Radiance 2.7.0 added to the anchor variants on gfx11.

## Outcome

One edit in one engine unit (libr4d's gdn recurrent update), no ABI or behaviour change: the predicate is the same, on `readfirstlane` copies of values that belong to the workgroup's sequence. The unit's gfx1100 vector spills go from 1256 (2.7.0) back to 956 (2.6.0: 960); on the Qwen4 two-XTX decode tape the row runs 9 percent faster and the pass span is 0.56 percent shorter.

## Detail

Why: 2.7.0 slowed gfx1100 decode by about one percent. A resource-usage bisect of the unit (docs/evidence/2026-12-10-rum48-gdn-spills) showed the flattened grid and the runtime staging flag cost nothing and the early bound line is the cause: it keeps the accepted count and the token count live through the prologue. Checking it on scalar copies keeps the exact bound without the live range. gfx12 gets the same code (readfirstlane is valid there and the values are uniform).
