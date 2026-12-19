# rad0107_gdn_update_scalar_bound

## Summary

Keeps the gdn recurrent update's early anchor bound (token count and accepted count) but checks it on wave-uniform scalar copies, which removes the vector spills Radiance 2.7.0 added to the anchor variants on gfx11.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen4-35B-A3B IQ4R over two 7900 XTX (gfx1100), qwen4-tp2-xtx-iq4r, one 192-token greedy request per launch
Mechanics: patch-lint clean; patch-package tests (apply, anchors, idempotence) and the unit-ownership tests pass; the resource-usage bisect of the libr3d-bc gdn recurrent unit for gfx1100 gives vector spills 960 (2.6.0), 1256 (2.7.0), 956 (with this patch), max 22 against 36.
Activation: the anchor-form gdn recurrent update variants (the ones with the second template flag set) are the changed kernels; their per-call time on the decode tape fell from 30.1 and 30.4 to 27.7 and 27.5 us.
Identity: the predicate is unchanged (negative or above RU_TMAX, or tokens above RU_TMAX, returns), evaluated on wave-uniform copies; Qwen4 MTP decode is not run-to-run deterministic (same-build launches diverge on near-ties), so a token-ID gate cannot discriminate; no output-affecting code changed.
A/B: dispatch-stamp ABBA, same 864-record decode tape: pass span 9576 and 9595 us (2.7.0 build) against 9554 and 9510 us (with the patch), -0.56%, within 0.25% of the 2.6.0 mean (9508 us). See docs/evidence/2026-12-10-rum48-gdn-spills/README.md.
