# rad0093_f2s_device_routed_test

**Status:** untested
**Plan item:** RUM19

## Summary

Preserves the RUM19 F2s native BF16 external-route device spike as an experimental managed test. No production arithmetic or gather fix is included.

## Outcome

Experimental only, never promoted. Observed regression on one gfx1100 card: 2,180 cells, 2,000 exact and 180 failing at M=129, always output row 128 (zero based). The test accumulates failures through all 20 cycles and exits nonzero. This is regression evidence, not device qualification or a performance claim.

## Detail

Payload provenance: the final F2s device spike, corroborated by f2s-tail-report.md and the window2 F2s card log. The matrix covers M={1,2,8,16,63,64,65,66,127,128,129}, nine variants and ten shrink/reexpand cells per cycle. The independent oracle and propagated BF16/f32 error envelope are preserved. No visible device or incompatible architecture explicitly SKIPs with exit 77; CTest records that skip, never a pass.

Source-based hypothesis, not established causation: at the recorded upstream revision fe12b49a610b, r3d_moe_gather.hip (around lines 118 and 148) appears to launch the band height without bounding writes to the sliced output view. This could overrun output and routing-weight views; earlier tails could hide the overrun within the allocation. No controlled change has established this cause. For the recorded provider and source revision, failure is expected until the gather view contract is fixed or the hypothesis is disproved by a controlled change. The M=129 regression is intentionally preserved.

Provider scope: selection defaults to upstream `libr3d` and accepts only `libr3d` or `libr4d`, rejecting `libr3`. The recorded card run exercised upstream `libr3d`; deployed `libr3` was NOT exercised. The recorded failure expectation applies to that provider and source revision, not to deployed `libr3` or an untested `libr4d` run.

Requires no other managed patch: MoeQ external routing and BF16 device rows exist at the pin, as do host oracle providers. rad0046 adds E4M3 rows, unused here. rad0091 is a separate host test; rad0092's selected-load F2 seam is unused. Production composition supplies its own patches independently.

CMake adds only this test to whole-core linkage, depends on libref/libavx and available device providers, and labels the test gpu with card resource locking. Teardown checks live bytes and live events against baseline. Allocation call counts are cumulative and printed as diagnostics only.

Build with HIP ON and gfx1100; device execution requires a separate lease. This packaging task performs compile-only verification with devices masked. No production set selects this patch; only experiment.f2s-device-routed selects it.
