---
id: KAB03
order: 0
plan: run-kernel-ab
state: completed
created-at: '2026-12-03T10:15:18.338777+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
---

# H13a executable one-cell W4H2 measurement adapter and offline oracle

## Description

>
> H13a implementation slice: existing H06/H07 measurement-only adapter now supports exactly M1/E512/TK10 W4H2<true> GU, N1280/K2560. Fixed operand wire format embeds H04 v3 capture plus canonical BF16/logical W4 planes; guarded allocations, cached capability preflight, production template enqueue, bounded HIP-event batches, separate checked launch, full exit receipt and raw BF16 output. Host sibling independently derives E4M3/INT8 references. No card launch, commit or push authorized.
>

## Steps

>
>
>

## Detailed Solution & Technical Design

>
>
>

## Code Samples & Guidance

>
>
>

## Files

>
> tools/lab/radiance/legacy_lane_bench.hip; legacy_lane_bench_contract.h; w4_decode_cell.py; legacy_lane_h13a.md; README.md; tools/tests/lab/test_w4_decode_cell.py; docs/reference/tooling/TOOL_DISPOSITION.md; docs/evidence/H13a/
>

## Validation

Independent finish: corrected receipt capability domains; final focused 12 tests pass and eight executed source mutants detected with original hashes unchanged. After confirmed H04 #2140 merge and local origin/main 62ec51273 merge with --no-commit, canonical H04 module integrated explicitly. Final masked lab/docs/disposition: 592 passed, 12 skipped, 279 subtests passed; exactly two unchanged native KLD reference-arm failures owned by queue-3/40. Earlier sibling/disposition 71 pass/75 subtests and docs/legacy/disposition 19 pass. Existing dual-ISA HIP/header/source/binary receipt hashes unchanged, reused without HIP rebuild or device run.

CI correction independently reproduced lead's guard/registry failures; execution geometry now parsed from validated headers, exact-cell admission classified A and diagnostic fixture/oracle declaration B with KAB03 ownership; no scanner/guard weakening. Unique disposition includes contract Markdown. Fresh full masked tools/tests/core + tools/tests/lab + docs/catalog: 1170 passed,11 skipped,446 subtests; only two unchanged native KLD reference-arm baseline failures queue-3/40. Both core defects pass. Fresh gfx1030/gfx1100 adapter rebuild exits0; missing-input refusal exits2 before device access with zero launches/no observed attributes. Current source/build/log hashes retained in H13a proof ci_correction.

Merged H13a evidence in `docs/evidence/H13a/`: gfx1030 positive smoke checked 3 × 12,800 BF16 values; two independent corruption controls refused the bad output and guard failure. Gfx1100 positive receipts cover six processes with the same full-output oracle; `decode-load-pilot.md` records the negative scheduling result. These receipts establish execution and checked output for the fixed legacy cell.

## Effort & Risk

>
>
>

## Standards

>
>
>

## Acceptance Criteria

Offline independent review, receipt corrections, authoritative identity reconciliation and canonical H04 integration complete; main H13 KAB02 and reviews preserved. KAB03 remains pending for exact leased card checks in legacy_lane_h13a.md: real launch/caps/guards/all 12,800 outputs/event/determinism/conversion parity. Native layout bridge and full conversion-chain timing remain before H13 comparison. CPU/compile checks do not establish device parity; ready to ship no for hardware-qualified execution. Two queue-3/40 baseline failures documented, not absorbed. No commit/push.

Close the implemented legacy fixed-cell adapter on merged positive smoke for both shipped ISAs and gfx1030 device rejection controls. Native replay and conversion remain separate H13 gates. Comparative qualification is deferred under owner direction.

## Notes

>
>
>

H04 canonical integration gate resolved after confirmed owner merge; local origin/main merge intentionally uncommitted. Remaining pending scope is device/card qualification and native whole-chain bridge, outside this no-GPU finish. Independent review findings incorporated.

Offline gate reassessment: offline lab merge ready: yes; hardware qualified: no. No offline merge blocker found: standalone opt-in EXCLUDE_FROM_ALL lab target, no install rule/production caller or changed production kernel; fixed-cell input/guard/receipt/oracle gates remain. Fresh masked focused/H04/docs: 76 passed, 118 subtests; disposition/inventory: 18 passed. Two unchanged queue-3/40 reference-arm baseline failures do not block merging this unqualified measurement-only preparation. ready to ship: yes applies only to this lab slice. KAB03 remains pending for the documented card checks, native bridge and full-chain measurement; none waived.

Lead standing shipping rule adopted: full masked core plus lab before every ship/re-ship, plus touched/docs guards; all new tools/lab files including Markdown need disposition. PR2143 re-shipping fixes real CI defects, not compiler-flake rerun. Offline lab scope only; hardware qualification and native bridge remain pending.

First H13a gfx1030 device check: three fresh leased executions with seed-17 full-geometry synthetic operands completed and all 12800 BF16 outputs per process passed the independent E4M3 oracle with unchanged launch receipts and exact input/output identities. Output bytes matched across processes. The shipped kernel code-object metadata confirmed wave32 on both supported ISAs. Corrected the host validator's erroneous gfx1030 wave64 assumption. Gfx1100 execution, device-side negative controls and qualification remain pending.

RV9809: both reviewed gfx1030 post-launch negative controls passed. The finite BF16 output fault changed one element, retained a successful launch receipt and was refused by the independent E4M3 oracle (1/12800). Output canary corruption stopped at copy_guards and the failed receipt was refused, with no output file. Record hashes in docs/evidence/H13a/gfx1030-negative-controls.json. No gfx1100 negative or comparative qualification claim.

Independent gfx1100 evidence review RV9810 rebound six positive executions to the shipped checker and sealed binary, with all 12800 BF16 values per process passing. Seven host mutations were refused and one input-rebound map removal was admitted, limiting addressing discrimination. The supplemental driver and lease transcripts were unavailable. Gfx1030 negative controls remain separately documented. Native parity and performance remain pending.

Closed the U1/U2 packed-weight load scheduling candidate after the matched 44-process gpu3 H13a pilot. Both fixture orderings had complete checked byte parity. Neither variant showed a repeatable row-time improvement. The pilot cannot resolve small effects at the existing repeatability qualification level. The raw-batch evidence and follow-up budget are in docs/evidence/H13a/decode-load-pilot.md. H13a device and native qualification obligations remain separately tracked.

2026-12-04 owner direction — DEFERRED (KAB03): repeat gfx1100 device fault matrix, expanded timing/repeatability, and detailed conversion/native parity or full-chain timing. Existing bounded legacy execution and oracle receipts stand. KAB06 and RUM19 continue to own the separate native replay and conversion integration work; no native parity claim.

## work: M

> ---
>
> # H13a executable one-cell W4H2 measurement adapter and offline oracle
>

## Change Log

- 2026-12-03T10:15:18.338777+00:00 (created-by): Created by agent

## Reviews

- RV4954
- 2026-12-03T10:20:25.606167+00:00 (updated-by): Updated: section:notes, section:reviews
- RV4956
- RV4957
- RV9809
- RV9810

## reviewed-at: ''

> ---
>
> # H13a author boundary audit: offline proof and unresolved integration gates
>

## Findings

>
> Both ISA builds and host formats/guards/oracle/receipt tests pass offline. No device correctness/timing qualified. H04 module is absent from this baseline and explicitly selected externally. Locally allocated KAB02 collides with H13 unmerged sibling's completed KAB02; reconcile through authoritative planning integration before merge. Independent review, device checks and native conversion/layout integration remain outstanding.
>

## Conclusion

>
> Implementation is reviewable; ready to ship no. This author audit is not independent review.
- 2026-12-03T10:24:56.599595+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-03T10:26:07.301382+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-03T10:32:22.946526+00:00 (updated-by): Updated: section:notes
- 2026-12-03T10:34:45.797595+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:effort_risk, section:standards, section:notes, section:state_pendingcreated_at_2026_12_03t09_43_56_923566_00_00_breadth_skill_created_by_agentwork_m, section:state_closedreviewed_by_reviewed_at, section:findings, section:conclusion
- 2026-12-03T11:02:02.764408+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-03T11:56:58.511708+00:00 (updated-by): Updated: section:notes
- 2026-12-03T14:25:53.299224+00:00 (updated-by): Updated: section:notes
- 2026-12-03T15:31:13.956645+00:00 (updated-by): Updated: section:notes
- 2026-12-03T20:55:09.944437+00:00 (updated-by): Updated: section:notes
- 2026-12-04T06:08:16.953498+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-04T06:08:22.049574+00:00 (state-transition): State: pending → completed
