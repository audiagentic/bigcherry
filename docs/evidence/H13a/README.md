# H13a executable legacy-side preparation

Existing opt-in H06/H07 adapter now has one `--execute` path for W4H2 gate/up,
M1/E512/TK10/N1280/K2560, guarded device planes, cached observed capability
preflight, bounded event batches, separate sentinel-checked launch, complete
launch/exit receipt and raw BF16 output. The host sibling reads canonical BF16,
logical W4 codes/scales and H04 v3 routes, and independently derives E4M3/INT8
BF16-boundary references. No production executor or kernel was changed.

[Contract, production source citations and exact card checks](../../../tools/lab/radiance/legacy_lane_h13a.md)
and [source/evidence hashes](proof.json) bind the offline proof. Raw artifacts
remain under `artifacts/lab/h13a/` in this task worktree. The requested stepwise
report was saved after each logical step in the external task report destination.

Author checkpoint: 11 host tests, 2 existing H06/H07 tests and the original oracle's
3,874 checks pass. Eight source mutations are killed. Both gfx1100 and gfx1030
compile; final offload inventory lists only these ISAs. Actual C++ input-refusal
receipt is tested before any device API. External H04 suite: 58 tests and 75
subtests pass. Broad masked lab/docs: 519 pass, 12 skip, 187 subtests pass;
two unchanged stale `27b-native-kld/reference` checks fail, matching prior H13
findings. An initial broad run had six additional test-output-location failures
from an in-checkout work-root override; those disappeared with configured root.
Strict extra-warning HIP compilation found the unchanged Quad16 unused `pack`
at production `moe_lane_gemm.h:871`; the normal dual-ISA build is diagnostic-free.

No valid-input device mode, GPU launch, timing/performance qualification,
conversion-chain measurement, commit, push or PR was performed. All commands
masked devices with `ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99`.

Independent finish corrected receipt admission of negative resource sizes,
invalid logical device/PCI address and ISA-inconsistent warp size. Final masked
focused suite: 12 tests pass, including eight executed behavioural source
mutations; original source hashes remain unchanged after mutation probes.
Final broad lab/docs: 521 pass, 12 skip, 204 subtests pass; the two unchanged
native KLD reference-arm failures remain with queue-3/40. Explicit sibling H04
plus disposition guards: 71 pass, 75 subtests pass. Raw finish logs are under
`artifacts/lab/h13a-finish/`; the proof records their hashes. No HIP/header changes
were needed during finish; existing source/binary/compile hashes were verified.

H04 PR #2140 subsequently merged. The task fetched and merged `origin/main`
at `62ec51273` with `--no-commit`; the merged owner module is selected explicitly
from this checkout. Final canonical lab/docs/disposition checks: 592 pass,
12 skip, 279 subtests pass; the same two queue-3/40 baseline failures remain.
No second H04 implementation was copied. Planning allocated KAB03
for H13a and preserved its original local author history there through authority
operations, removing the erroneous local KAB02 identity while leaving main's
completed H13 KAB02 history untouched. Independent KAB03 and RUM19 reviews
record the finish. KAB03 stays pending for hardware qualification.
Device attrs/occupancy, actual canaries, output correctness,
conversion parity, event validity and deterministic replay remain UNVERIFIED
until the documented card-window checks run. Full native layout/conversion
integration and H13 paired analysis remain separate work.

Offline merge assessment: the standalone target is opt-in and EXCLUDE_FROM_ALL,
has no installation rule or production caller, and changes no production kernel.
Fresh masked focused/H04/docs tests pass (76 tests, 118 subtests); disposition
and inventory checks pass (18 tests). No offline merge blocker was found.
The two unchanged queue-3/40 reference-arm failures concern baseline preparation;
they do not block this isolated lab slice. Card parity, native integration and
full-chain measurement remain mandatory before hardware-qualified use or H13
comparison acceptance. KAB03 stays pending for those checks.

Scope of readiness: merging this measurement-only, unqualified lab preparation.
No hardware check, production admission rule or qualification claim is changed.

offline lab merge ready: yes; hardware qualified: no

ready to ship: yes

CI correction: launch geometry now comes from validated operand/capture header fields; pointer-table/output sizes and receipt dimensions derive from those parameters and validated geometry. The exact-cell reader admission bound is classified A and synthetic fixture/oracle geometry B through the existing model-constant guard, both owned by KAB03; guard scope and logic are unchanged. All new lab files, including the wire-contract Markdown, have disposition rows. Fresh masked core + lab + docs: **1,170 passed, 11 skipped, 446 subtests passed**; only the two documented native-KLD reference-arm baseline failures remain with queue-3/40, and no core failures remain. The current source rebuilt for gfx1030/gfx1100; fresh missing-input refusal reports zero launches/no observed attributes. Current hashes and raw logs are in proof.json under ci_correction; older compile/raw receipts are historical checkpoints. No valid-input device execution or hardware qualification was performed.

## First gfx1030 device check

Three fresh processes on a leased RX 6900 XT executed the seed-17 operand file
at the full H13a cell geometry. The fixture contains synthetic activations and
weights. Each process completed 63 launches, passed guard and immutable-input
checks and resource cleanup, and produced the same BF16 output bytes. The
independent E4M3 oracle checked all 12,800 elements per process, including both
input and output identities from the raw launch receipt.

HIP reported wave32 on gfx1030. The shipped dual-ISA binary's kernel metadata
independently confirmed wave32 for gfx1030 and gfx1100. The original receipt
validator rejected the actual gfx1030 wave size. The corrected validator
admitted all three unchanged receipts. HIP reported an all-ones unsigned
constant-memory field, which is retained as raw telemetry and does not establish
the kernel's constant-memory usage.

[Receipt hashes and observations](gfx1030-first-check.json) record this
functional cell check.

## Gfx1030 device negative controls

Two disposable builds changed only the final checked output, after its kernel
synchronized and before guard readback. Both builds retained gfx1030 and
gfx1100 code objects. Both controls ran on the RX 6900 XT against the same
seed-17 operand file used for the positive check.

| Control | Observed refusal |
| --- | --- |
| One finite BF16 output overwritten | The adapter exited 0 with guards intact. All other output elements matched the positive run. The receipt-bound E4M3 oracle exited 2 with `oracle mismatch: 1 / 12800`. |
| Output guard prefix overwritten | The adapter exited 2 with `copy_guards:CanaryCorruption` and wrote no output. The oracle refused the receipt with `receipt failure`. |

Both receipts recorded 63 launches and six finite positive event durations.
Those durations describe the fault builds' launch sequence. The controls
establish failure detection for the tested gfx1030 cell. Gfx1100 negative
controls, native parity and full-chain qualification remain open.

[Compact evidence](gfx1030-negative-controls.json) binds the operand, binaries,
mutations and raw launch receipts by hash.

## First gfx1100 device check

Six fresh processes executed the seed-17 cell on two reported RX 7900 XTX cards,
one card per fixture in the reported lead-scheduled windows. Lease-acquisition
transcripts are unavailable. Three processes used the frozen identity
slot-map operand and three with the nonidentity slot-map fixture, which is the
same frozen content with only the slot-map entries of the two extreme routed
experts (model experts 0 and 511) swapped. Each process completed 63 launches,
passed guard and immutable-input checks and resource cleanup, and produced
byte-identical BF16 output within its fixture. The independent E4M3 oracle
(wave32 receipt rule, #2148) checked all 12,800 elements per process,
including both input and output identities from the raw launch receipts. The
output bytes match the sealed gfx1030 first-check outputs.

The nonidentity fixture keeps the weight sections in ascending sorted-runtime-
slot order, so a correctly addressed kernel is expected to produce output
identical to the identity fixture; the fixture exercises the nonidentity
map's acceptance and oracle path. Removing the swap and rebinding the receipt
input hash was admitted by the host oracle: these values do not establish
detection of omitted slot translation or expert-identity addressing faults.

[Receipt hashes and observations](gfx1100-evidence.json) record this
functional cell check, including per-process hashes, host mutation results and
provenance limits. The primary wrapper and bounded device driver survive; the
supplemental inline driver and both lease-acquisition transcripts are unavailable.
Receipt-reported device identity does not independently attest lease ownership.
Gfx1100 device negative controls, native parity and full-chain performance
remain open.
