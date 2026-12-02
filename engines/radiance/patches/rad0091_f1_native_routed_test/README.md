# rad0091_f1_native_routed_test

**Status:** untested
**Plan item:** RUM19

## Summary

Adds the bounded BF16 external-route native MoeQ host test (RUM19 F1 slice 1) and registers it for whole-core linkage. A host-only proof that the engine's own routed-expert declaration and issue run on the host backend from external route ids and weights, against an independent oracle.

## Outcome

Experimental and GPU-unqualified; selected only by the f1-native-routed experiment, in no production set. libref is the strict bit-exact gate with eight mutations that must fail; libavx resolves and issues and records its documented fast-silu divergence without gating. Mixed expert classes, local-versus-helper result slots, the quantised routed arm and device execution are not covered.

## Detail

Experimental host test on the pinned Radiance source. The payload preserves the reviewed final F1 test verbatim. Native CMake glob discovery registers the executable; the whole-core list supplies rad_core linkage and exports for provider DSOs.

No managed patch dependency is required: MoeQ external routing and the BF16 libref/libavx rows exist at the upstream pin. rad0046 adds device E4M3 rows, which this test does not use; rad0002 adds remote transport hooks, which this bare host arm does not require. Production composition includes those patches independently.

Run with RAD_WITH_HIP=OFF, RAD_TEST_STRICT=1, masked devices and F1_PROVIDER=libref or libavx. Baselines require 202 checks / 4 cases. F1_MUTATE=all-nan must fail. Libref uses a bit-exact independent oracle. Libavx numerical agreement is NON-GATING; it checks real row membership, finite deterministic output and mutation differences from a same-process unmutated control.

This does not qualify quantised execution, mixed classes, helper result slots, transport, or device execution. State remains untested pending independent review. No promotion.
