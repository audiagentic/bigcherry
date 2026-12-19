---
id: VTP57
order: 0
plan: run-dense-27b-virtual-tp
state: deprecated
created-at: '2026-11-24T04:47:19.958194+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# IQR decode and prefill: finish measured vocabulary and trellis costs

## Description

One libr4d-bc owner for residual head/trellis decode and prefill (absorbs VTP58 and IQR-specific VTP50). Existing native GEMM, gated single-band, head/embedding and padding-only block skip are delivered; use exact current rank partitions and selected forms. Remaining NT3/4 spill, mixed-block overhead, per-weight decode cost or feasible sharing only when exposed. No new libr3 rewrite or repeat of rejected 64x256/gated17-32 designs. Compare actual IQ8R and IQR on same layout; retain independent quality and resource gates.

## Steps

1. Reconcile current owned libr4d-bc rows, rank partitions, actual decode/prefill reach and head resources; use existing padding-skip and rank receipts. 2. Profile residual head and trellis costs vs IQ8R, cold/warm and actual serving; consider transpose-free or lower per-weight decode and viable band sharing only on measured opportunity. 3. Validate same-harness baseline, exact byte/resource/geometry checks for changed forms and unaffected controls. 4. Matched serving ABBA and exact first-token rows; record gain or measured rejection, explain remaining gap. RCS27 owns harness coverage, VTP37 shared arithmetic gate.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Byte identity of outputs (one process, full bytes) at 1-64 rows: head at the four class widths and the rank shares of 2 and 3 ranks; trunk shapes, both trellis kinds, chained and unchained, gated and plain.
- Resource table (VGPR, spill, waves) of every changed instantiation before and after; cold and prefetch-warm replay; then the serving A/B against the int8 container. Regression-only gate for each step.

## Effort & Risk

Medium. Risk is occupancy and re-read traffic when slicing; the form-and-arch rule keeps the old path where it wins.

## Standards



## Acceptance Criteria

- No spill in the head tile at any token-tile count; head at 17-32 rows no more than twice the 16-row time.
- IQR container decode ms/step no slower than the int8 container at 1, 4 and 6 streams on the same layout, or the remaining gap is explained by a measured per-op cause.

Transferred VTP58: for a justified prefill candidate derive accumulator/LDS/register budget and prove actual traffic sharing; byte-identical outputs at 129..2049 rows including tails, ragged N, chained/plain/gated and both trellis kinds, unchanged unaffected controls. Every changed symbol resource clean (no spill/lost wave) and faster all affected points or documented rejection; cold and prefetch-warm replay against same-harness shipped-equivalent route and INT8 on both architectures, gfx1201 >=50 launches and window agreement, exact prompt 136..256 first-token comparisons and Gate E as applicable. Resolve five harness-vs-shipped IQR resource discrepancies or compare like-for-like flags; do not claim release effect from isolated replay. Archive tall 64x256, no rerun without new evidence.

Transferred VTP50 IQR scope: record actual reachable IQR shim/native layout and remaining sites with explicit no-reach/no-gain/identity reasons; exact integer and order-preserving floats, byte/resource gates and independent KLD for order changes. Cold/warm and actual matched 1/4/6-stream decode and prefill ABBA, acceptance and text; no extrapolation from one rank. Existing VTP57 spill/head <=2x and IQ8R parity-or-explain requirements remain. Padding-only blocks already skipped (#1797); distinguish mixed padding and NT3/4; 44 equal hashes each arch but two gfx1201 tiny unpadded K512 timing cells nonpass (4.05/4.17%). Do not mark integrated serving gain from 12-23% isolated partition improvements.

## Notes

**2026-11-24 trace.** Step-phase trace (rank 0, two XTX, 2020.8.7). Verify pass ms by rows 4 / 8 / 16 / 24: int8 container 30.9 / 31.1 / 33.5 / 36.7; IQR container 39.8 / 40.0 / 43.1 / 74.8. Drafter passes are identical for both. Decode ms/step in the 12-arm ABBA: 24.39 vs 34.60 (1 stream), 28.04 vs 38.50 (4), 30.92 vs 61.41 (6); first-token latency +10% at 512 tokens, +4% at 2048 (prefill is not the exposed side). Quality (exact wire, spec depth 0): mean KLD 0.001535 vs 0.001979, top-1 97.34% vs 96.99%. Related: VTP56 (wide tile), VTP50 (shim families).

**2026-11-25 status.** Shipped: vocabulary head tile (#1501), IQR accumulate-once (#1505), native fragments (#1507), head cut for three ranks (rad0063/rad0064). IQR container on three ranks, ms/step at 1/6/8 streams: 21.5 / 29.9 / 33.0 against 20.2 / 28.5 / 31.2 for the int8 container (+4..8% time for 21% fewer bytes; before this series 30 / 56-61 / 58-60). Sweep of 2020.9.2 against 2020.8.7 and 2020.11.1 against 2020.11.0 found no regression. Rejected: letting the fused gated fold take 17-32 rows (rad0065, local only): it regressed the serving A/B, so the gated band stays at 16. Residue: the vocabulary-head tile at three and four token tiles still spills a little (52 and 204 bytes private); the three-rank head pads 33.6% extra rows (class re-cut needs a token-probability table). Why six bit is not faster than eight: the computed-trellis tile spends about 10 vector ops per weight after native fragments (about 7.6 in decode proper, the rest in the tile's transpose, packing and fold) against about 11.5 available per weight at the card's bandwidth; removing the hash and byte-sum entirely saves only 10-15%, so the floor is the tile structure, not the code. A transpose-free tile is the open design (deep-speed session).

2026-11-26 roadmap reconciliation at 165d6f724: Narrow to remaining head NT3/NT4 private bytes, padding/row-class cost and actual per-weight decode bottleneck; shipped head, native fragments and chained wide forms in bc-iqr. Use docs/evidence/2026-11-25-iqr-deep-ship and overlay verification. No reimplementation of already gated 44 symbols or archive candidates; byte identity/resource/replay and actual serving only where changed. Keep acceptance explanation of residual IQ8R gap.

2026-11-30 format rebaseline: RAD36/RAD47 historical small-M/row-crossover findings are reusable methodology for actual IQR target verification and vocabulary rows only. Do not reproduce obsolete MXFP4 target model timings; preserve independent output, resource and serving gates and qualify any changed reachable drafter path separately.

2026-11-30 RV4840: VTP58 and IQR-specific VTP50 residuals consolidated here. Current bc-iqr owner and #1797 device ID-range padding skip verified; archived 64x256 tall-tile was 555/555 equal, no spills, 240-246 VGPR and 47616 LDS, no win at 72 cold points, largest 4-6% slower. Keep patch and no-go. Five same-source harness resource differences unresolved. Current serving effect of padding skip not established; no new pass claimed.

Historical original scope before 2026-11-30 consolidation (not execution instructions):


**Problem.** The 27B trellis-coded 6/7-bit IQR container (22.5 GiB, 22% smaller than the int8 one) decodes slower than the int8 container on two XTX cards (2020.8.7, step-phase trace, rank 0): the verify pass takes 39.8 ms against 30.9 ms at 4 rows (1 stream), 43.1 against 33.5 at 16 rows, and 74.8 against 36.7 at 24 rows (6 streams): +9 ms/step at 1-4 streams, 2x at 6 streams. At 4 rows the trunk GEMMs take 19.8 ms (computed-trellis tiles 11.4 + gated gate/up form 8.5) against 14.7, and the vocabulary head 5.3 ms against 0.87. At 24 rows the head takes 26.9 ms and the trunk 29.8 against 18.3. Static resource records of the gfx1100 code objects explain the cliff: the head tile spills at every token-tile count (1280, 5576, 8196, 11012 B private at 1-4 tiles, 240-256 VGPRs) and runs two integer matrix passes per 128-K block through the WMMA compatibility shim; 17-32 rows use two tiles, 5x the time for 1.5x the rows. The trunk's 17-64 row path is the wide tile, which spills 3.6 KB in every trellis instantiation; the existing two-slice 16-row route covers only the 4-bit rotated table form.

**Goal.** Decode of the IQR container at or better than the int8 container's speed (fewer bytes should win), with byte-identical outputs.

### Original steps

1. Head tile: accumulate the two integer passes (high and low halves of the 16-bit activation) in the gfx11 layout and convert once per block (exact integer sums, bit-identical); remove the spill with a constexpr rule on tile count and arch (for example 16-token slices above 16 rows, re-reading the class weights per slice, if replay shows re-reading is cheaper than the spill).
2. Trunk trellis GEMMs at 17-64 rows: extend the slicing (or cap the wide tile's token tiles) to the computed-trellis and table-trellis forms, keyed on form kind and arch.
3. Trunk trellis decode at 1-16 rows: measure the per-weight ALU cost of the computed trellis against the plain int8 tile at equal bytes (VGPRs, instructions per decoded weight, stream- or ALU-bound) and decide the lever from the numbers.
4. A/B on the serving layout after each step: IQR container against int8 container, ABBA, 1/4/6 streams.

2026-11-30 RV4853 controlling disposition: Correct prior notes after locating docs/evidence/2026-11-29-tp3-27b-baseline-2030.8. Q6BC and Q4BC reach padding skip; Q6BC decode 22.22->22.12,23.34->23.41,26.34->26.41,37.91->37.95ms at 1/2/4/8 streams; same-day TTFT -0.2/-0.5/+0.1% at 2K/8K/32K, long 255743 prompt passes, BF16 quality 8240 positions. Release comparison does not isolate 0.12-0.14ms head saving, raw run folders not retained. Recognize existing serving regression proof, no repeat merely for padding skip. Stored padding removal only conditional measured memory/compute gain and exact indexing proof.

2026-11-30 RV4853 evidence correction: docs/evidence/2026-11-29-tp3-27b-baseline-2030.8 is full TP3 serving regression evidence for padding skip. q6bc/q4bc reached it; q6bc 1/2/4/8 stream changes -0.4/+0.3/+0.2/+0.1%, same-day 2K/8K/32K TTFT -0.2/-0.5/+0.1%, 255743 prompt passed, BF16 quality 8240 positions. Releases differ beyond this patch; isolated 0.12-0.14ms saving not attributable end-to-end. Raw run folders not retained, summary per seed preserved. Do not repeat merely for padding skip. Stored padding removal conditional on measured recoverable VRAM/compute and exact layout/index/gather proof.

2026-12-19 plan pass: deprecated, not completed. The 27B q4bc/q6/q6bc IQR configs it compared were retired (#2754); every shipped 27B config is IQ8R. Open residual: card-free check whether IQ8R serving reaches the vocab-head tile that spills at 3-4 token tiles; if so, move that to VTP36.

## Change Log

- 2026-11-24T04:47:19.958194+00:00 (created-by): Created by agent
- 2026-11-24T04:47:38.589362+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-11-25T19:02:10.841773+00:00 (updated-by): Updated: section:notes, section:title

## Reviews

- RV4760
- 2026-11-30T00:02:09.027888+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:04:45.382787+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:24:46.010917+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:26:40.143910+00:00 (updated-by): Updated: section:notes
- RV4840
- 2026-11-30T03:04:41.031046+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T03:04:48.543216+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T03:04:56.593901+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T03:05:04.208624+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:08:19.380826+00:00 (updated-by): Updated: section:notes
- RV4853
- 2026-11-30T03:23:18.227685+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:28:55.833692+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:52:47.603769+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:53:29.143036+00:00 (state-transition): State: pending → deprecated
