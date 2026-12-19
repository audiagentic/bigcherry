---
id: VTP55
order: 0
plan: run-dense-27b-virtual-tp
state: superseded
created-at: '2026-11-23T21:26:04.398434+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Trace-gated helper request and mailbox launch-chain optimisation

## Description

One bounded follow-on to ENG01 (absorbs RAD28/29/30/54). Focus only on measured exposed request-front, publication, merge/retirement or result-transfer costs; preserve each candidate distinct and allow NO-GO without implementation. Use existing worker replay, actual provider row shapes and matched serving A/B; not another scheduler, transfer-format study or placement programme. Historical waves-per-SIMD/grouped spill experiment rejected; selected gfx1030 decode kernels were spill-free.

## Steps

1. Consume ENG01 same-step attribution; record stage/launch/sync table, actual row provider/resource/occupancy and measured worthwhile bound. 2. Test only admitted isolated route/activation-front fusion or conditional RAD28/29/30/54 mechanism using existing replay and archived code/design. 3. Verify bytes, route ownership, complete ticket/retire checks and negative controls before serving; independent RAD10/RAD46 quality and liveness. 4. Separate diagnostic launch trace and cold replay from paired unprofiled serving; record gain or NO-GO, no automatic promotion. No rerun of rejected waves cap or RAD25 blocking wait.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Byte identity of expert outputs against the host reference and the shipped kernel at every tested row count.
- Resource record before / after; cold timing on the tail card; flashnext-4gpu decode ms/step ABBA (3 seeds) for any change that ships.

## Effort & Risk

Medium. The tail card is used only by this layout; gains there reach the step only while the tail is the pacer, which VTP54 measures.

## Standards



## Acceptance Criteria

- The launch and sync table is committed; a change ships only with a measured flashnext-4gpu step gain above the seed spread; otherwise a NO-GO with the table.

Transferred RAD28 distinct output-transfer mechanism: captured rows 1..4096 compare mapped_direct vs VRAM reduction plus single/chunked same-stream DMA. Record reduce/copy/publish/total request latency, bytes, GPU power, exact output and decode no regression. Only on measured crossover derive auto per device/build/row band; four rotated serving pairs and kill test, no extra armed queue. Publication after transfer; preserve RAD42 chunk visibility/retirement. Retain unchanged default and archive loser. Encoding RAD41, combine RAD23 and CPU BAR RAD51 remain separate.

Transferred RAD29: current shared atomic vs wave-aggregated and block prefix scan on captured 8..4096 rows; uniform in-bounds wave32/64 votes, exact route set/ownership/capacity, empty/full/sparse and partial wave, multiple helpers, reduction-order/output identity, publish speed and prefill A/B/decode unchanged. Archived experiments/radiance/RAD29-rad29-route-compaction/change.patch is untested on hardware; rebase only if justified. Transferred RAD30: local mask only with all existing immutable ticket/sequence/epoch/slot/status/count/bounds/router weight/duplicate checks retained; chunked tail wait and finish lifetime preserved. Malformed fault controls, matching layer timings and output, prefill/decode no regression. Route-mark is the sole current identity gate, not a dispensable read.

Transferred RAD54: full checked packet docs/reviews/astra-performance-2026-11-18/IMPLEMENTATION-HANDOFF.md section RAD54 is binding. Protocol review, BRBC05 actual runtime members first; only fused nonconsumer after existing argument/shape/mask/shadow guards. Same-stream immutable pass ticket/stamp check, zero published slots/combine, valid eoff, no mutable ticket read or parent-count reset; consumer and ordinary add unchanged, finish/seal and parent bank lifetimes preserved. Card-free exactly-once/admission/owner tests and separate GPU trap children, TP1 negative/TP2 alternating consumer positive, sparse/zero routes, previous nonzero parent counts and epoch/bank switch, real eager and recorded/AQL ordering, exact tensor/count/stamp parity. Separate launch trace and three-seed paired unprofiled serving, quality/no-regression; fewer launches alone not speedup.

## Notes

Ceiling basis (2026-11-24): the 6.8 ms gap is a per-request model fitted from whole-run helper averages (two request sizes, prefill included) against the engine rank's mailbox wait; it is a compute ceiling under stated assumptions, not a measured bound, and the wait is not separable from transport with the data we have (the lab trace is not reachable from a production start). The libr2 waves-per-SIMD change is judged by its own resource table, cold replay on the tail card and a flashnext-4gpu step A/B, not by this model.



**2026-11-24 closed NO-GO on the GEMM and placement side.** (1) The waves-per-SIMD cap experiment (a constexpr rule for gfx10.3) was bit-identical but slower in 26 of 54 cold cases, and the source audit shows production decode on the tail never reaches the grouped expert GEMM that carried the spills: helper rows 1-8 use the dedicated GEMV kernels and 9-32 the dedicated few-rows kernels. (2) The helper's own kernels (gfx1030, 2020.8.5) are spill-free: GEMV forms 31-114 VGPRs, the few-rows forms 77-184 VGPRs, wave32, most using the packed dot instruction. (3) Placement is derived from capacity and heat, not from a speed ratio: the two XTX helpers take candidate experts in heat order until each VRAM budget is full and the tail takes the remainder from the cold end (9546 + 9546 + 5986 of 25078; total budget 59.5 GiB against 59.3 GiB of experts, so the cards are full), leaving the tail 24% of the experts and 14% of the routes. (4) Stage times, tail against XTX (large lane): routes 1.7x, gate/up 1.9x, quant 1.5x, down 1.0x, reduce 1.9x, against the 1.875x nominal memory-bandwidth ratio of the two cards: the tail sits at its card's memory and latency class. What remains is the per-request floor (about 190 us against 105 us), a launch-chain question tracked separately as a bounded replay before any brief.



**2026-11-24 split verdict.** REJECT the waves-per-SIMD rule for the RDNA2 helper (bit-identical but slower in 26 of 54 cold cases; production never reaches the kernel). ACCEPT-WORK, ranked and not started: a fused front end for the helper request (the four route kernels and the activation preparation as one or two launches; about 0.5-0.7 ms a pass; risk: it changes the helper request path and needs byte identity on routes), after the larger items.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 3: do not repeat rejected waves-per-SIMD sweep; production GEMV/few-row kernels already spill-free. Only remaining measured exposed request front/launch-chain work; actual worker harness and lane/route/quant kernels; derive launch dependency ordering and preserve sequence/completion, route compaction and exact output. Historical 0.5–0.7 ms/pass estimate not guarantee. No extra persistent queue or busy wait; archive no-go. RAD25/28/29/30/54 conditional on current trace.

2026-11-26 roadmap reconciliation at 165d6f724: Narrow to request-front and launch-chain latency after VTP54. Rejected waves-per-SIMD and placement attempts stay no-go; no repeated grouped-GEMM spill sweep. Safe cleaner non-regressing implementation accepted; any performance claim requires actual measured gain above noise. Preserve all historical evidence.

2026-11-30 controlling scope (RV4793): RAD25 is deprecated / measured NO-GO on the tested ROCm 7.2 wait mechanism, not an ordinary trace-gated implementation candidate. Retain RAD28/29/30/54 only where current traces show their specific overhead, preserving the existing resource, byte identity and serving gates. RAD25 requires its archived re-entry condition.

2026-11-30 RV4835: RAD28/29/30/54 residual candidates and full safety/validation transferred here. No claim they are implemented or profitable. RAD29 archived code retained; RAD28 separate mechanism from encoding; RAD30 sole validation gate; RAD54 checked packet retained. ENG01 owns attribution, BRBC05 member identity, RAD10 concurrent correctness, RAD46 tail quality. RAD25 and grouped GEMM waves no-go unchanged.

## Change Log

- 2026-11-23T21:26:04.398434+00:00 (created-by): Created by agent
- 2026-11-23T21:26:33.858915+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-11-23T22:51:54.858796+00:00 (updated-by): Updated: section:notes
- 2026-11-23T23:11:26.103416+00:00 (updated-by): Updated: section:notes
- 2026-11-23T23:21:57.000342+00:00 (updated-by): Updated: section:notes
- 2026-11-25T18:52:03.109656+00:00 (updated-by): Updated: section:notes
- 2026-11-25T22:03:42.008057+00:00 (updated-by): Updated: section:notes, section:title

## Reviews

- RV4793
- 2026-11-30T00:44:27.393092+00:00 (updated-by): Updated: section:notes
- RV4835
- 2026-11-30T02:47:46.920551+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T02:47:54.930213+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:48:02.186442+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:48:09.731756+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:48:24.521944+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:40:19.227099+00:00 (state-transition): State: pending → superseded
