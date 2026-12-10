# rad0102_native_device_weight_tables

**Status:** validated
**Plan item:** none

## Summary

A single-stream device-only native helper may claim its prepared pointer tables once after a successful warm step and quiescence. The context retains the allocation and selected kernels; the caller owns stream-ordered table updates and generation-resident weight lifetimes.

## Outcome

The opt-in patch applied to the current Radiance 2.6.0 composition. A rebuilt private R9700 fixture passed 32/32 numerical cases, 6/6 invalid-request refusals, 8/8 cancellations and 2/2 reopens. Rebuilding the historic M16 prequeue worker with that core preserved 194.52 engine tok/s versus 194.71 for the original worker, with exact 512-token IDs and top-20 log probabilities. This was a single helper-only comparison, not a current full-runtime qualification.

## Detail

Select `native-device-weight-tables` explicitly. No production caller or shipped profile selects it. The claim rejects stagers, direct weight operands, other domains, another lane, pending residency changes, and repeated claims. The historical helper fixture used static generation ownership; live generation turnover, memory accounting and integrated helper lifecycle remain unqualified. See `docs/evidence/2026-12-08-qwen4-device-tables/README.md` for the bounded test receipt.
