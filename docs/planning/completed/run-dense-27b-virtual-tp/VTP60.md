---
id: VTP60
order: 0
plan: run-dense-27b-virtual-tp
state: superseded
created-at: '2026-11-27T10:22:17.436914+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Native scheduler qualification: fast gates, measured phase correlation and serving boundaries

## Description

Own the remaining native scheduler host CTest and simulator qualification, effective defaults, measured phase costs and held-out correlation. RCS26 owns affected build scope; RCS27 owns all discrete kernel/native tool qualification including former RCS28 and VTP60 kernel-tool requirements. VTP63 owns uncovered production concurrency cells; ENG04/06 KV quality/capacity. Reuse existing RUM09 analyzer, MRC08 records and MEN17 independent release gate. No duplicate scheduler, kernel tuner, workload catalog or store.

## Steps

1. Reuse seven native CTests and deterministic screen; finish fresh combined launcher, effective profile/default audit and missing/skipped/mutation refusal. 2. Finish native simulated age clock, measured phase costs and acceptance distribution, exact frozen scenario/seed/clock/trace hashes; preserve fairness and reject strict aggregate-cap experiment. 3. Reuse RUM09 analyzer and native diagnose, qualify only needed phase attribution seam with matched untraced control, actual rank/provider and request lifecycle, coverage and on/off parity. 4. Hold out model/layout cohorts, compare predeclared throughput/latency/fairness and independent quality; reuse VTP63 serving evidence and RCS27 discrete oracles. 5. Bind existing MRC08/MEN17 records; retire redundant adapters only after equivalent coverage.

## Detailed Solution & Technical Design

See docs/design/radiance-fast-qualification.md sections 1–9: exact native CTest, effective defaults, workload selection, measured-cost replay, evidence routing and acceptance. S1/S2 independent of GPU and MRC08; S3–5 consume existing owners. Review findings incorporated.

## Code Samples & Guidance



## Files

docs/design/radiance-fast-qualification.md; existing owners only. VTP59 retains tuning, RCS26–28 retain kernels, MRC08 retains record/export and MEN17 retains final acceptance.

## Validation

Native exact build, fake linkage, no model/GPU; fail missing/skipped tests, stale core, malformed cost and unknown geometry. Mutation controls for known overlap loss, default drift, slot/admission/cancel/count; validate cost uncertainty, actual row evidence and held-out hardware. Verify existing record/export privacy, exact candidate/reference, failed host gate prevents GPU. See design §8.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] Exact composed native CTest build, effective default gate, missing/skipped fail, mutation controls and fresh combined run.
- [ ] Use native rad-tune for declared kernel variants and rad-kbench for independent correctness/replay; retain RCS family selection and demonstrate equivalent coverage before removing wrappers.
- [ ] Extend native simulator rather than fork it; identical frozen scenario, cost table, clock, seed and policy produce identical schedule hash and metrics across repeated runs; missing/uncertain costs nonpass for qualification.
- [ ] Native diagnose calibration and held-out hardware correlation by model/layout, with predeclared throughput/latency/fairness budgets and independent numerical quality.
- [ ] Existing MRC08 and MEN17 exact candidate/reference, privacy, coverage and fail-closed gates; no duplicate tuner, controller, workload catalog or evidence store.

Controlling boundary: RCS27 owns the native rad-tune/rad-kbench kernel and exact graph/KV/TP equivalence requirement above, including wrapper retirement; VTP60 consumes its evidence rather than runs a separate tuner. Historical 544-cell deterministic screen uses hypothetical costs, fixed acceptance and no staging; do not repeat solely for provenance or claim qualification. Fresh combined CTest/default audit, injected clock, acceptance distribution, calibrated phase costs and held-out fairness/latency remain. rad0072 unmerged and GPU trace unproven; use existing phase analyzer and require actual rank/row mapping, matched untraced control, lifecycle and phase count correctness if adopted. Existing quality and exact release gates unchanged.

Transferred VTP63 independent serving stage: use exact VTP59 method and owner-accepted 4096 target in named TP3 q8 and TP2 short configs. Reuse compatible existing results, do not rerun already accepted cells solely because of this consolidation. Run only uncovered concurrency 2/6, page/speculative-row/session-limit/KV-pressure boundaries, staggered and mixed arrivals and supported other dense/Flash-Next layouts. Declare per-class latency and noise budgets incl longest single event gap before judging, repeated matched fresh-start cohorts, exact prompt/output/effective settings, independent quality for changed setting. Each uncovered cell has a receipt or explicit owner-approved dropped reason, classify regression, only owner-approved setting change. Reuse ENG01 and RAD10 exact workload receipts, separate instrumented traces from latency acceptance; MRC08 cohort and MEN17 binding still required. Not a prerequisite for the current bump; no extra broad concurrency sweep. Original scheduler simulation/host gates remain independent.

## Notes

Owner direction: reuse Radiance tooling first. Native 2.3 source slice 90bca121c9dcee4cac6cf2b41a8d7b3e verified; commit 724ebe40c replaced manual linking with attested native CMake/CTest. Seven native cases, 18,221 assertions, 0.21 s rerun; 31 Python checks; injected default drift rejected and restored. Initial host build 151 s. Fresh combined launcher and full profile audit remain. Upstream sim_burst supports seeded acceptance and configurable linear costs; mixed target and clock not yet wired. Prefer upstream-compatible changes over new BigCherry implementations. Evidence docs/evidence/VTP60-native-host/summary.json.

Native sim_burst extension implemented with mixed-step cost injection, strict synchronous burst completion, output traces and schedule SHA-256, frozen synthetic cost curves and Pareto search. 34 policies x 4 workloads x 4 cost hypotheses = 544 cells, two runs per cell, all hashes and metrics identical; rerun with stricter parser byte-identical. 40 Python tests passed. Evidence docs/evidence/VTP60-deterministic-screen/simulation-summary.json. No simulated age clock, real per-phase calibration, acceptance distribution or canonical gate integration yet; do not promote based on synthetic results. VTP59 hardware screen uses exact 2.3 candidate. Extend native simulation only, not a second scheduler.

2.3 candidate IQ8R TP2 prefill execution screen: six managed starts, 30 reports/90 one-token requests. First cache-enabled screen exposes 6K prefix reuse; corrected cold arms use no-prefix-cache=true. Median TTFT (128/512/2048/4096/6144): base 99.01/270.96/987.86/1991.60/3064.25 ms; pipeline on min256 100.29/220.50/755.67/1535.91/2430.31; same with 4096 batch 97.69/219.72/756.20/1486.87/2385.49. Best 4K TTFT -25.3%, 6K -22.2%; no short regression established. TTFT is not pure kernel timing. Scraped counters can lag/include calibration. Native rad-tune and rad-kbench CLI only accept bf16/i8 KV; native rad-tune command also denied by allowlist. Reuse shared set_build_kv_format for exact FP8 declaration, add TP ownership/pipeline settings and rank-aware geometry as needed, validate same serving graph and independent correctness before tuning cache use. Do not tune wrong graph. Next combine pipeline with prior scheduler finalist and test matched mixed arrivals, ABBA, quality; do not alter production yet. Evidence docs/evidence/VTP60-prefill-screen/summary.json.

KV follow-up: native rad0071_native_kv_tools patch commit 1bd1b5d45 on isolated bump-based node/native-kv-tools branch shares engine KV validation and resolver with rad-tune/rad-kbench, all 7 existing formats, capability refusal. Applied/idempotent against composed 2.3 source; both host tools and packed KV test compiled; native execution denied by allowlist; patch untested, not in production recipe. Remaining exact TP ownership/geometry and actual rank-aware tuning. 2.3 IQ8R TP3 8 streams, cache disabled, fixed 0/200ms/2048: FP8, bf16_i8, bf16_fp8, bf16 aggregate 512/128 279.415/285.169/278.786/281.212, 4096/512 180.170/178.669/180.664/176.294; no preemptions, clean stops, same prompt hashes/counts. Single repeat only. KV summary docs/evidence/VTP60-kv-format-screen/summary.json. I8/FP8_V4/K6_V4 queue blocked. Reuse ENG04/ENG06 evidence and RSC12: short and long 8k/32k/100k/248k where capacity allows, matched fixed physical capacity separately, quality KLD and retrieval against independent BF16 reference; assess kernel, prefill/decode, memory and power; no new formats unless existing ones leave a demonstrated gap. Do not promote format or tuning cache without independent quality and exact serving graph.

TTFT phase instrumentation first increment: stream_bench.py records client start/first/end wall timestamps alongside monotonic TTFT, input+output wall rate and all-step counter rate. Pure-decode token/step and token/time ratios now withheld unless mixed counter observed zero; missing/reset counters not assumed zero; per-round revision 2. 35 targeted tests passed. TP2 2.3 cold tuned pipeline 4066 input/1 output: 1495ms client TTFT, 1493.423ms scheduler prefill step, 2722.604 computed prompt tok/s. Rank model-pass span 1470.7ms, subsequent two draft-pass spans about21.3ms, residual ~3ms unattributed. Both ranks valid, tape entirely unclassified; no additive kernel family/communication attribution. Evidence docs/evidence/VTP60-ttft-trace/summary.json; matched fresh-start untraced control, general analyzer, tape segment ownership, native request timestamps, per-phase token counters and MRC08 integration pending. No production default changed.

Extended existing RUM09 analyzer with single-request prefill/first-token mode --prefill-ranks, rank interval union, draft/overlap/unattributed durations and step-count checks. Replayed actual TP2 trace: 1495.006506 ms client, 1470.676011 main,21.294446 draft,3.036049 unattributed; all GPU segments unclassified. 37 targeted tests passed. Evidence phase-analysis.json. Native live-op trace patch rad0072 commit d611b548e in node/live-prefill-trace (isolated bump-based worktree): shared phase ring, actual lane/op index/collective status, preserves capture and replay; unclassified capture envelope not compute. Applied and CPU radiance build passed; GPU-enabled build request blocked, no GPU trace with patch. Patch untested/not in recipe; exact row/provider mapping, capture coverage, mixed/request lifecycle and on/off parity gates outstanding. Fold into RUM09 once qualified.

RV4754: use already integrated native host tests, stream phase correction and receipts for baseline. Full rad-tune/rad-kbench format extension, simulator evolution, phase-trace production seam and held-out tuning campaign follow baseline unless required to prove affected regression; no experimental recipe promotion. Committed portion integrated, separate staged amendment remains in source worktree.

Host mixed-step floor investigation: scratch scheduler SHA matches candidate, existing upstream explicitly permits one 64-row quantum per participant even above learned cap. Prior rank0 trace 59 mixed model passes: 104 rows109ms, 129-256 rows median159.93ms, 257-512 median221.95ms; decode-only median46.09ms; instrumentation overhead and no full-step claim. Native strict aggregate learned-cap experiment (arrival order, not rotating) evaluated deterministic pairs across four workloads and two explicitly hypothetical costs; trace-informed 8x4K/512 throughput188.65->107.72 simulated t/s, TTFT14.045->33.241s, p95 gap46->117ms; 4K/128 64.71->32.63, lower p95 but poor throughput. Fails upstream one-quantum and auto-interleave fairness contracts. Reject, no GPU candidate warranted, scratch restored/hash identical and full sched_test + 7 host CTests pass. Existing scheduler_screen now validates trace row sums and records mixed rows/participants/modeled misses, 33 Python tests pass. Evidence mixed-step-floor.json. Future latency improvements require reduced native small-mixed fixed cost or a separately qualified fair policy, not blind lowering of cap or new scheduler. Preserve known defaults; baseline qualification still separate.

Owner approved focused historical recovery pass (RV4755): target TP3 exact seed1 512/192 aggregate >=353.615 t/s (within2% of legacy360.8315, provisional; historical 8-stream decode noise0.26ms is not aggregate noise). Preserve TP2 gains, matched TTFT/gap, quality and exact wire; prior TP2 W is lossy. Match older RUM06 4K/256 as additional bridge. First bounded configuration screen pipeline floors128/256/512 on same enhanced build, 75ms target, 2048 batch, FP8, no prefix, stock observe. Existing all-reduce piece sweep rejected one-piece; don't repeat. Native architecture already has shared quantized activations, norm/add/quant and GDN/gated fusion; verify active row eligibility before new owned enhancements. No new shared KV/streamed/arena or scheduler architecture in bump; only promote confirmed win with repeat controls and independent quality. Correct previous initial mixed cap: 512 on real TP3 2048 batch; 128 was smaller host fixture.

Completed 128/256/512-row pipeline floor screen plus matched installed 2.2 2020.24.1 control: 24 successful rounds, four fresh starts, matched exact prompt/output counts, FP8/TP3 exact, batch2048, target75, prefix off, stock observe. 512/192 aggregate t/s 343.173/342.399/294.933/351.310; 4K/256 107.588/107.114/83.954/106.637; 4K p95 gaps 214.045/213.467/306.983/214.103 ms. Reject512, retain256 (128 near-flat). Historical RUM06 6,6,4 exact 4K/256 four rounds match all eight input hashes/counts, aggregate90.6675, worst TTFT19.732s, gap61.798ms; recent 2.2/2.3 throughput higher but latency inherited worse. One pair short deficit 2.5%, not conclusive regression. Kernel diagnostic name sets identical, op bands libbciqr156 each, libr3 4050->4051, host3709->3710; not live per-shape provider equivalence. DFlash tree asked by 2.3 probe but depth3 chain unchanged; rad0028 synchronizes only chains, wider TP3 tree requires rank0 tokens AND parents agreement across arches before safe qualification. No wider tree test. Owned IQR small-tile source retained, int8 WMMA helper refactor requires exact hardware replay if selected as regression suspect. Evidence tp3-historical-recovery.json. Old arm initial gateway interruption clean-stopped, retry passed; raw archived. Historical control 0ms target differs from tuned75; exact short historical acceptance still open.

Exact candidate TP3 IQ8R collective geometry ABBA 4x256/2x256/2x256/4x256: same FP8, exact wire, tune pieces4/fuse1/once1/duplex1, pipe min256, batch2048, target75, no prefix, stock observe. Four fresh managed starts and 16 successful matched-prompt rounds, pre/post receipts, 8 portable exports, 0 preemptions, clean stops. Pooled 512/192 medians 4 groups 344.5355 t/s, TTFT2.001s, P95 gap40.154ms; 2 groups341.3955,2.054s,40.001ms. 4K/256 106.884 vs104.746 t/s, TTFT15.810 vs16.199s, P95 gap213.366 vs218.498ms. No compelling gain: retain4 groups, no production change. Historic360.8315 short throughput still above provisional target; investigate actual per-rank small-batch replay vs old binary, not more grid/pipeline sweeps. Evidence tp3-collective-recovery.json. No numerical quality claim for experimental geometry; no formal acceptance. DFlash tree not active at chain depth3; do not enable wider on TP3 until rank agreement over token AND parent arrays qualified.

2026-11-29, from superseded VTP42: the production prefill governor (rad0036) shipped; its replay simulator, policy-equivalence and wait-bound tests were not delivered. Any of that which fast qualification needs is assessed here; no second scheduler.

2026-11-30 RV4826: discrete native tool requirements transferred to RCS27, scope to RCS26. This remains distinct scheduler/simulator acceptance; all historical tests and negative strict-cap result preserved. VTP63 owns actual remaining production boundary runs, ENG04/06 KV quality. No new GPU campaign or implementation in this cleanup.

2026-11-30 RV4898: VTP63 absorbed as actual serving stage, not completed. Host/simulation and real workload acceptance distinct; reuse exact VTP59 evidence and shared current cohort, no replay of passed 4096 cells without changed scope. RCS27 now owns former RCS26 affected selection and discrete kernel gates. No changes to scheduler or settings.

2026-12-04 rad0036 narrow scheduling component slice (RV9815): moved exact existing governor header and Scheduler key/load definitions to components/scheduling with managed CMake/build identity attachment. Scheduler::init, step clock/reservation and Config/service/metrics semantics preserved. Exact-pin stock41/tier45 composition, configured actual scheduler/config/tests syntax and native parser 11 checks passed. Full masked gates 1297 passed/19 skipped/435 subtests. Full native scheduler execution and broader qualification remain outstanding; measurement lease prevented heavy archive build. No GPU checks, production settings, commit or push. Progressive receipt ${COORD_ROOT}/slices/03-rad0036-prefill-governor/report.md. Ledger chg_20261204_092525_move-the-existing-prefill-gove_1832. Item remains pending; this is not qualification closure.

## Change Log

- 2026-11-27T10:22:17.436914+00:00 (created-by): Created by agent

## Reviews

- 2026-11-27T10:25:47.614063+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4753
- 2026-11-27T10:53:09.767000+00:00 (updated-by): Updated: section:steps
- 2026-11-27T10:53:26.112245+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:53:34.034298+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-27T11:04:47.040381+00:00 (updated-by): Updated: section:notes
- 2026-11-27T11:17:37.522329+00:00 (updated-by): Updated: section:notes
- 2026-11-27T11:27:49.418209+00:00 (updated-by): Updated: section:notes
- 2026-11-27T12:01:46.381304+00:00 (updated-by): Updated: section:notes
- 2026-11-27T12:11:05.716331+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:13:29.031686+00:00 (updated-by): Updated: section:notes
- 2026-11-27T21:55:58.438831+00:00 (updated-by): Updated: section:notes
- 2026-11-27T22:07:08.762956+00:00 (updated-by): Updated: section:notes
- 2026-11-27T22:28:47.909252+00:00 (updated-by): Updated: section:notes
- 2026-11-27T22:32:17.975269+00:00 (updated-by): Updated: section:notes
- 2026-11-29T00:57:39.209787+00:00 (updated-by): Updated: section:notes
- RV4826
- 2026-11-30T02:31:37.319636+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T02:31:44.891525+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:31:52.663291+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:56:22.832154+00:00 (updated-by): Updated: section:title
- 2026-11-30T05:56:30.664592+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:56:38.850296+00:00 (updated-by): Updated: section:notes
- RV9869
- 2026-12-04T09:29:06.383664+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:40:35.312124+00:00 (state-transition): State: pending → superseded
