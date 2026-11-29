---
id: VTP59
order: 0
plan: run-dense-27b-virtual-tp
state: completed
created-at: '2026-11-27T09:44:54.101057+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Fix medium-prompt concurrent prefill and decode batching (post 2.3 bump)

## Description

BC 2020.23.2 IQ8R TP2, 4096-token target and 128 generated tokens: four concurrent streams yield 42.25 aggregate tok/s and 11.08 s max TTFT, versus two streams 49.79 tok/s and 4 s. Decode tokens/step collapse from 6.05 to 3.10 without KV preemptions. Owner requires fix before bump completion.

## Steps

1. Audit resolved defaults and provenance on all shipped layouts: historical, 2.2, candidate. 2. Sparse boundary screen, then repeated fresh-start ABBA on anomalies. 3. Isolate interleave, mixed target, chunk budget, busy chunk, pipeline, governor and depth using measured critical path, not Cartesian sweep. 4. Reuse VTP42 simulator and scheduler tests; no duplicate controller. 5. Qualify per model/layout class, preserve long policy. 6. MRC08 matched cohort records and MEN17 exact runtime gates before bump.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Tier A: 64/128/256/512/1024/2048/4096/6144 and max context minus output reserve; output 32/128/512/1024; concurrency 1/2/4/6/8 and admission limit+1. Sparse screen first; exact realized B-1/B/B+1 at tile, chunk, checkpoint, page and speculative-row boundaries; repeat anomalies ABBA. Tier B: staggered arrivals, short beside long, sustained decoding beside prefill, independent/shared prefix cold/warm, cancellation and KV pressure. Long profiles 8k/16k/32k/64k/100k within capacity. IQ8R TP2/TP3, IQ6R V4 TP3, long fp8/bf16/bf16i8, FlashNext IQ4R/HCBF16 helper/native, single-card control. Match actual token IDs, model/drafter, power, topology, seed and effective config. Measure prefill and mixed duration, pure decode, active rows/step, prompt progress, TTFT, event and token gap tails, output throughput, errors/preemption, fairness, KV and independent quality. Predeclare noise/latency budgets.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] Audit all shipped effective defaults and preserve intentional policies with provenance and tests.
- [ ] Boundary/arrival screening recorded; classify all regressions with matched independent repeated cohorts; no silent omissions.
- [ ] Per-class settings improve medium concurrency without material short/long/mixed or quality regression; explicit noise and latency budgets; separate profiles if needed.
- [ ] Earliest-regression history comparison delivered by VTP61 (release bisect 2020.8.5 -> 2020.24.1) and its result applied here.
- [ ] MRC08 and MEN17 bind exact old/current/candidate runtime and workload; candidate qualification before promotion.
- [ ] Merge validated implementation and evidence on the 2.3 pin (after the bump merges).

## Notes

Regression history: pre-2.2 default interleave=0; 2.2 defaults to auto:1 when omitted (documented upstream review 2026-11-18 and RUM08). FlashNext was explicitly protected but standard Qwen profiles were not. Earlier Qwen model was MXFP4, so direct historical speed parity not established. 2.2 IQ8R TP2 four-stream 4K/128 screen: interleave 0 54.879 output/410.158 decode tok/s, max TTFT 8068 ms, p95 gap 974 ms; fixed 2 54.019/334.455, 8164/947 ms; fixed 2 + mixed target 100 ms 41.836/193.816, 10964/139 ms, 512 prompt throughput falls 233.136 to 173.321. auto:0.25 50.014/219.278, 9122/947 ms. None qualified across all metrics. Existing mixed target controls aggregate prefill allowance during active decode; no new competing controller before controlled sweep. Preserve effective scheduler default drift audit as explicit bump gate. See docs/evidence/VTP59-scheduler-20261127/summary.json.

Owner 2026-11-27: extend concurrency to eight streams. Released TP2 defaults to six sessions; compare unchanged production cap separately from experimental eight-session cap, verify memory admission and active sequence counts, and use eight-session TP3 as topology control. Sweep 512/4096 prompts and 128/512 output, then validate mixed arrivals and quality. 250 ms mixed target + interleave 0 at four streams: 48.394 aggregate, 406.638 engine decode tok/s, 9.307 s max TTFT, 247 ms p95 event gap; promising compromise but not qualified.

Eight-session TP2 admitted 65536 tokens, 2.24 GiB KV/card and no preemptions. Same eight-session setting: 4096/128 auto:1 48.618 output/187.655 decode tok/s, 20.052 s max TTFT, 29.941 ms p95 gap; interleave 0 + mixed target 250 ms 50.435/640.001, 18.624 s, 265.936 ms, 23.27 tokens/step vs 4.90. 512/128 auto 262.466/554.707 vs tuned 252.609/654.547, so short end-to-end throughput drops 3.8%. These are screening measurements, not a production qualification. Larger batch budget 4096 with same mixed target isolates prefill throughput; retain 2048 and eight-session controls. Require repeat starts and quality, long/short arrivals, six-session production cap control, TP3 and candidate before final selection.

Completed eight-stream screens (3 reps each): 4096/512 auto 126.244 aggregate, 243.853 decode tok/s, 27.014 s max TTFT vs 0+250 ms 156.078/565.703, 18.951 s, 205 ms p95 gap. Raising batch budget to 4096 with 0+250 ms for 4096/128 gives 52.133/642.389, 18.025 s, 266 ms p95 gap. All owner exits clean; no preemptions in eight-stream screening. 19 benchmark report summaries retained; raw local evidence archived. Prefill remains limiting; next isolate pipelined prefill on supported TP2 and TP3 (already explicitly enabled on TP3), measure pure prefill and mixed-step timing separately, tune admission and latency using measured costs, verify quality and repeated starts before promotion. No production configuration changed.

TP3 IQ8R same release, 1/8 streams, 128 outputs, one repetition per cell, targets 128/1024/2048/4096/6144. Auto:1 eight-stream decode 721/400/245/220/137 tok/s vs interleave 0 + 250 ms mixed target 733/612/648/694/671. Aggregate 527/183/93/58/41 vs 502/182/110/61/45. Max TTFT 0.510/4.456/10.096/16.527/24.164 s vs 0.642/3.939/7.753/15.173/21.275 s. Tuned 128 prompt wall throughput -4.7%; event gap at 4K 250ms vs 24ms. Both clean stops, screening not qualification; exact boundary cases, fresh-start repeats, historical match, quality and other models pending. 29 reports in summary.

Fast host scheduler screen implemented in tools/lab/radiance/scheduler_burst.{cpp,py}, reuses real upstream sched_test.cpp and existing HIP-off rad_core archive. 62 scenarios, 18,157 checks, 0.06 s CPU (0.08 wall), 5.4 s compile/link; 23 launcher and existing kernel-harness pytest checks passed. Synthetic cost injection demonstrates 8x4096/128 auto 201 decode-containing steps peak 5 vs tuned 79 peak 8; all 1024 outputs and exact input rows completed. Not a GPU prediction; existing 2.2 host build scheduler/test source hashes match inspected 2.2 snapshot, not full candidate provenance. Promote to CTest in canonical build lane, generate scenarios from MRC08 workload keys, replay measured per-class cost curves, add negative mutation and arrival/KV pressure cases, native effective default drift tests; use unit_harness/kernel-group replay for changed kernels, narrow full serving gate for real latency/quality/communication.

VTP60 owns reusable fast qualification integration; see docs/design/radiance-fast-qualification.md. VTP59 retains pre-bump production scheduler qualification.

Use VTP60 native-first tuning path: rad-tune for kernel variants only, rad-kbench for correctness/replay, rad-info for scope, native --diagnose for measured serving and phase costs, sched_test sim_burst for deterministic policy screening after minimal mixed-target and clock extensions. Compare fixed and adaptive settings by workload progress, throughput, latency and fairness with frozen cost/acceptance bands. Retain full production quality and matched old/candidate serving qualification; do not treat simulation as hardware measurement.

2.3 exact candidate 69cccadc518f5282d312b0d84a08bc01: 6 managed IQ8R arms, 18 reports, all successful clean stops, no preemptions, matching prompt hashes/counts per cohort. TP2 0/250ms/4096 candidate 512/128,4096/128,4096/512 aggregate 261.646/52.583/157.212 vs auto 270.558/48.221/123.241; 4K512 p95 gap47.074ms vs auto34.82 and tuned 2048 budget203.904. TP3 0/200ms/2048 gives 278.018/61.314/189.469 vs auto296.786/62.496/148.594; 4K512 p95 gap41.186 vs34.287. TP3 0/100ms/4096 288.157/58.467/182.9, 4K128 decode715.476 but wall throughput lower. Recommend TP2 4096 budget and TP3 200ms 2048 as long-response finalists; retain default short-response controls. Single repetition only; require ABBA, mixed arrivals, latency bounds and independent quality; no production promotion. Evidence docs/evidence/VTP60-deterministic-screen/candidate-gpu-summary.json.

Combined 2.3 TP2 (pipeline on/min256 + 0/250ms/4096) and default: 3 reps each 512/192,4K/128,4K/512. Aggregate 355.173/60.880/172.127 vs 318.721/48.497/128.521; max TTFT 2.017/15.135/16.448s vs 2.638/20.020/26.102s. P95 long gaps 233/225ms vs29/37; no preemptions, matching actual prompts. Historical 2020.8.5 same target 512/192 TP2 335.7 aggregate/569 engine decode vs 355.173/673.717; old prompt identities not verified. TP3 default 347.917/570.182 vs tuned 350.280/644.140; old 361.2/574. TP3 tuned original interrupted after short workload; retry separate. Do not promote without ABBA, mixed arrival/quality and latency budgets. Evidence docs/evidence/VTP60-combined-screen/summary.json.

TP3 retry completed 3 reps each: 4K/128 aggregate 61.224 vs 56.919, engine decode 663.669 vs 221.807, TTFT 15.156 vs17.083s, p95 gap215 vs25ms; 4K/512 aggregate178.884 vs148.314, engine decode574.025 vs287.700, TTFT15.724 vs22.357s, p95 gap164 vs35ms. Retry separate launch after interrupted tuned short arm; all completed reports matched prompts and zero preemptions; not fresh-start ABBA. Prior single-run 189.469 not repeat median. TP2+TP3 totals 36 completed rounds. Do not select universal default; investigate latency-oriented profile and per-step efficiency.

TP3 IQ8R cold FP8 KV, eight streams, pipeline on/min256, batch2048, interleave off: fresh-launch ABBA mixed target 200/50/50/200 ms. 4K/512 aggregate 188.209/179.742/179.111/180.963 tok/s, max TTFT 14599.65/15818.91/15877.36/15615.70 ms, p95 event gaps 41.129/163.733/161.008/173.433 ms. 512/128 aggregate 270.325/280.315/278.785/278.959, max TTFT 2134.39/1973.44/2006.00/1989.36 ms, p95 gaps 194.062/40.337/40.248/40.697 ms. Eight completed reports, same prompt hashes and token counts, zero preemptions; all owner and stop exits zero. 50ms repeat stable, 200ms varies with schedule; text hashes differ, no independent quality gate. No universal default or production change. Evidence docs/evidence/VTP59-latency-abba/summary.json; raw evidence via existing evidence_dir. Next screen intermediate target and explicit interleave under mixed arrivals, trace phase variance and qualify quality independently.

RSC19 integration on node/serving-config-enhancement a3969b3c6: native /diagnostics before/after checks via existing lab-record adapter against exact manifest and explicit scheduler expectation. 100/150ms single-repeat TP3 IQ8R FP8 cold arms: 4K/512 aggregate 179.990/186.543, p95 gap 161.933/41.349ms; 512/128 aggregate 281.492/269.749, p95 gap 166.390/174.782ms. Same prompt hashes and token counts as ABBA, zero preemptions; no new default. Evidence owned once by RSC19 at docs/evidence/RSC19-VTP59-latency/summary.json after integration. Continue 75ms, interleave, mixed arrival, phase and independent quality gates using the shared receipt path; use matched inspector v3 once integrated.

RSC19 matched owner build 927a24bf85c2ac29d3dbe0b779063323, evidence commit c96b60638 on node/serving-config-enhancement: 75/50/75ms TP3 IQ8R FP8 cold, six reports all automatic pre/post receipt verified, identical prompt hashes and token counts vs earlier arms, zero preemptions. Short aggregate 279.875/270.253/279.928 t/s, p95 gaps 40.065/165.666/40.445ms; long aggregate 188.774/180.289/180.855 t/s, gaps 41.509/161.219/162.438ms. 75ms stable short results but two long scheduling regimes; no production promotion. Continue mixed arrivals, explicit auto interleave and phase attribution, independent quality and topology qualification; evidence docs/evidence/RSC19-VTP59-matched-owner/summary.json after integration.

VTP60 live trace qualification (node/live-prefill-trace e802b5b34, docs/evidence/VTP60-live-phase/summary.json). Same trace-experiment build control/trace 75ms TP3 cold, 4K512 180.396/151.656 t/s, 512128 278.761/228.477; tracing perturbs timing ~16-18%, not a performance selection. 969 valid pass records per rank; all three ranks exactly reconcile 253 long and 57 short main steps incl phase counts. Long trace mixed model pass median ~222ms at 452 rows, all_reduce and gemm_nt_q largest device interval categories (overlap, not additive wall). Historical matched owner 75ms fast vs slow: pure prefill 9/4, mixed 39/63, waiting max 3/7, earliest TTFT 6.49/2.69s, worst 14.57/15.76s; points to admission regime, not simply kernels. First trace run had runner stop CLI argument error, stopped with signal, retained separately and excluded from passing pair. No provider attribution or quality proof. Automatic-interleave runner preparation tool call blocked; no new interleave experiment yet. Continue arrival/admission controls and mixed workloads on matched enhanced owner.

RV4754: required baseline gate is resolving documented concurrent medium-prompt regression with matched old/new evidence and no unacceptable short/long/quality regression. Preserve FlashNext four-card layout; TP3 27B focus. Existing screens guide selection but single runs and tracing are not qualified. New shared KV mode and exhaustive policy/arrival tuning are follow-ups, not reasons to delay baseline unless a regression is demonstrated.

Matched TP2 regression screen: released 2.2 bc-radiance-2020.24.1 vs candidate 927a24bf85c2ac29d3dbe0b779063323 default vs tuned pipe on/min256 batch4096 interleave off mixed250; three repeats at 2/4 streams, 4096/128 and 512/128; 36 rounds, all exact prompt hashes and per-stream token counts matched, paired native receipts and six portable exports, zero preemptions. Long aggregate 2/4: old49.662/42.315, default50.790/42.763, tuned49.998/56.798; four-stream worst TTFT 11.0095/10.9684/7.7688s, p95 gap28.606/27.465/273.160ms. Short aggregate 148.286/229.950,153.690/232.900,159.728/218.523. Existing inversion persists at default; tuned restores scaling but materially worsens latency, not promote. Need narrower latency-safe scheduling, repeat ABBA and mixed/quality qualification. Evidence baseline-matched-tp2.json. Failed lab setup and record attempts preserved; no GPU lease left. Native record validity still unverified, no formal acceptance claim.

Historical raw recovery: 18 ab-tp2 VTP36 records indexed. Seed1 2020.8.5 W (TP2 wht6) and T (TP3 exact) both have 6 successful eight-stream rounds across two launches. Content-addressed records verified, all eight prompt SHA256 and actual prompt counts match existing 2.3 512/192 screen exactly; all generated counts 192. TP2 historical seed1 median327.1015 t/s/2496.67ms max TTFT/36.5655ms p95 gap vs tuned355.173/2017.25/37.732. TP3 360.8315/2053.02/38.5305 vs tuned350.280/1987.82/40.298. Same cohort inputs now established, but historical engine/model provenance remains legacy and launch spread differs; not independent formal acceptance. Eight older 4K/256 RUM06/RUM09 records recovered with same seed1 prompt family; different output length than 4K/128 or 512, distinct tuning. See historical-cohort-reconciliation.json. No need to repeat all historical short benchmarks.

Focused TP3 governor screen on exact candidate 927a24bf85c2ac29d3dbe0b779063323: 8 streams, 4096/512 then 512/128, 2 reps each, FP8 KV exact wire, pipeline min256, batch2048, interleave off, target75. Three verified fresh-start policies arrival; budget factor1.0/remaining/512 exemption/120000ms; cap2/remaining/512/120000ms. All 12 rounds complete, prompt hashes and actual counts match, paired tuning receipts, six portable exports, zero preemptions, clean stops. Long throughput / max TTFT / p95 event gap: arrival180.3305/15.596s/154.171ms; budget125.088/27.277s/162.6465ms; cap114.489/30.842s/158.798ms. Short throughput281.9865/278.9115/275.8155. End mixed-target misses/steps142/144,347/351,440/444, learned cap64 across all (one geometry quantum); source busy_cap raises effective allowance for participant fairness and backfill, so target is soft and reducing numeric target alone is unlikely to fix latency. Restricted admission worsens 8K-context burst performance; reject these arms, preserve long-profile governor and existing defaults. Evidence tp3-governor-screen.json. No new engine patch or qualified production setting. Next isolate per-mixed-step row/participant floor vs decode cost using native metrics/host scheduler simulation; only change scheduler if a latency-safe fair policy can be proven. Baseline release gate remains open; avoid repeating already covered screens.

Host mixed-step floor investigation: scratch scheduler SHA matches candidate, existing upstream explicitly permits one 64-row quantum per participant even above learned cap. Prior rank0 trace 59 mixed model passes: 104 rows109ms, 129-256 rows median159.93ms, 257-512 median221.95ms; decode-only median46.09ms; instrumentation overhead and no full-step claim. Native strict aggregate learned-cap experiment (arrival order, not rotating) evaluated deterministic pairs across four workloads and two explicitly hypothetical costs; trace-informed 8x4K/512 throughput188.65->107.72 simulated t/s, TTFT14.045->33.241s, p95 gap46->117ms; 4K/128 64.71->32.63, lower p95 but poor throughput. Fails upstream one-quantum and auto-interleave fairness contracts. Reject, no GPU candidate warranted, scratch restored/hash identical and full sched_test + 7 host CTests pass. Existing scheduler_screen now validates trace row sums and records mixed rows/participants/modeled misses, 33 Python tests pass. Evidence mixed-step-floor.json. Future latency improvements require reduced native small-mixed fixed cost or a separately qualified fair policy, not blind lowering of cap or new scheduler. Preserve known defaults; baseline qualification still separate.

Owner approved focused historical recovery pass (RV4755): target TP3 exact seed1 512/192 aggregate >=353.615 t/s (within2% of legacy360.8315, provisional; historical 8-stream decode noise0.26ms is not aggregate noise). Preserve TP2 gains, matched TTFT/gap, quality and exact wire; prior TP2 W is lossy. Match older RUM06 4K/256 as additional bridge. First bounded configuration screen pipeline floors128/256/512 on same enhanced build, 75ms target, 2048 batch, FP8, no prefix, stock observe. Existing all-reduce piece sweep rejected one-piece; don't repeat. Native architecture already has shared quantized activations, norm/add/quant and GDN/gated fusion; verify active row eligibility before new owned enhancements. No new shared KV/streamed/arena or scheduler architecture in bump; only promote confirmed win with repeat controls and independent quality. Correct previous initial mixed cap: 512 on real TP3 2048 batch; 128 was smaller host fixture.

Completed 128/256/512-row pipeline floor screen plus matched installed 2.2 2020.24.1 control: 24 successful rounds, four fresh starts, matched exact prompt/output counts, FP8/TP3 exact, batch2048, target75, prefix off, stock observe. 512/192 aggregate t/s 343.173/342.399/294.933/351.310; 4K/256 107.588/107.114/83.954/106.637; 4K p95 gaps 214.045/213.467/306.983/214.103 ms. Reject512, retain256 (128 near-flat). Historical RUM06 6,6,4 exact 4K/256 four rounds match all eight input hashes/counts, aggregate90.6675, worst TTFT19.732s, gap61.798ms; recent 2.2/2.3 throughput higher but latency inherited worse. One pair short deficit 2.5%, not conclusive regression. Kernel diagnostic name sets identical, op bands libbciqr156 each, libr3 4050->4051, host3709->3710; not live per-shape provider equivalence. DFlash tree asked by 2.3 probe but depth3 chain unchanged; rad0028 synchronizes only chains, wider TP3 tree requires rank0 tokens AND parents agreement across arches before safe qualification. No wider tree test. Owned IQR small-tile source retained, int8 WMMA helper refactor requires exact hardware replay if selected as regression suspect. Evidence tp3-historical-recovery.json. Old arm initial gateway interruption clean-stopped, retry passed; raw archived. Historical control 0ms target differs from tuned75; exact short historical acceptance still open.

Exact candidate TP3 IQ8R collective geometry ABBA 4x256/2x256/2x256/4x256: same FP8, exact wire, tune pieces4/fuse1/once1/duplex1, pipe min256, batch2048, target75, no prefix, stock observe. Four fresh managed starts and 16 successful matched-prompt rounds, pre/post receipts, 8 portable exports, 0 preemptions, clean stops. Pooled 512/192 medians 4 groups 344.5355 t/s, TTFT2.001s, P95 gap40.154ms; 2 groups341.3955,2.054s,40.001ms. 4K/256 106.884 vs104.746 t/s, TTFT15.810 vs16.199s, P95 gap213.366 vs218.498ms. No compelling gain: retain4 groups, no production change. Historic360.8315 short throughput still above provisional target; investigate actual per-rank small-batch replay vs old binary, not more grid/pipeline sweeps. Evidence tp3-collective-recovery.json. No numerical quality claim for experimental geometry; no formal acceptance. DFlash tree not active at chain depth3; do not enable wider on TP3 until rank agreement over token AND parent arrays qualified.


Owner decision 2026-11-28: VTP59 is no longer a bump prerequisite. The concurrency inversion and the TP3 short-prompt deficit against 2020.8.5 already exist on installed 2.2 (TP2 4-stream 4K/128 old 42.315 vs candidate default 42.763; TP3 512/192 2.2 351.3 vs 2020.8.5 360.8), so they are not 2.3 regressions. The bump gate is MEN24's no-regression check against 2020.24.1 only. Stop historical-recovery and tuning screens on the bump branch; resume this item on the 2.3 pin after the bump merges, starting from VTP61's bisect result. All screens above remain valid evidence and are not repeated.

Direct kernel replay vs installed 2.2: all 3197 common owned IQR instruction symbols identical per architecture, 347 matched timing cases; equal-call GEMM B/A .990526 gfx1100 and 1.002293 gfx1201; logits 1.008191 and 1.000194. No kernel rewrite justified; timing-only, not correctness qualification. Evidence kernel-recovery.json and raw VTP37-kernel-recovery. Historical recovery deferred under VTP61 per d9a015982.

2026-11-28, on the 2.3 pin (installed bc-radiance-2030.0.0; bigcherry-2). VTP61 found no release regression: a fresh 2020.8.5 is level with 2020.11.4 and 2020.24.1, so nothing historical is applied here. Existing knobs only; stock power; prefix cache off; fresh managed start per arm; native receipts held at start and end; two launches per arm; latency budget: p95 event gap not more than 10% above the default, TTFT max not higher, no workload more than 3% slower. (1) TP2 qwen27b-2xtx: pipelined prefill on, min rows 256, max-num-batched-tokens 4096, interleave and mixed target at their defaults. 4x4K/128: 58.2 vs 43.4 t/s, TTFT max 7.57 vs 10.75 s, p95 gap 29.4 vs 34.7 ms, decode 26.9 vs 25.1 ms/step. 2x and 6x 4K/128, 4x4K/512 and 4x512/128 are all better or level within the budget, so the four-stream inversion is gone. KLD 0.001969 vs 0.001985, top-1 96.64 vs 96.59%, both pass. Interleave 0 + 75 ms with the pipeline holds throughput at 49.4 but its gap is 133 ms. Verdict: new TP2 default. (2) TP3 qwen27b-tp3, 8 streams: the chosen interleave 0 + 75 ms does not confirm as latency-safe on 2030.0.0. All four 4K/512 runs landed in the slow regime, with a p95 gap of 164 vs 34.5 ms (178.7 vs 149.5 t/s). max-num-batched-tokens 4096 alone is within the budget: 512/192 at 378.2 vs 345.5 t/s, TTFT max 1.61 vs 2.25 s, gap level; 512/128 at 308.0 vs 284.3; 4K/512 at 154.5 vs 149.5, gap 31.0 vs 34.5 ms. KLD 0.001287 vs 0.001379 (the default reproduces the bump's canonical score), top-1 97.37 vs 97.22%, both pass. Verdict: new TP3 default batch 4096; interleave and mixed target stay at their defaults. The 262k qwen27b-tp3-long* profiles are not measured and are left unchanged. Evidence: docs/evidence/2026-11-28-vtp59-post-bump-concurrency. The config change ships in its own PR. Open: a mixed-arrival screen (short beside long) and the IQ6R/FlashNext layouts.

2026-11-29 (docs/evidence/2026-11-29-vtp59-long-batch, 2030.10.0, bf16_i8): long config measured, A 2048 / B 4096 / C 4096+ckpt 2048+prefill-span 2, mirrored, VTP59 cells plus decoders beside 32K/100K. B and C both rejected on the latency/throughput limits and both 12% slower at 256K; long keeps 2048, no config change. Acceptance audit: (1) shipped defaults: authored values and matched-parser result for all 21 configs recorded; effective bring-up values shown for 27B only, Flash-Next not collected. (2) Boundary/arrival screening: NOT met. No repeated matched cohort at the exact boundary prompts and no short-beside-long arrival screen on the 2.3 pin; this run covers sustained decoders beside a long prompt. (3) Per-class settings: TP2 and TP3 short qualified 2026-11-28 (fp8 KV, not repeated with bf16_i8); long keeps default; qwen27b-tp3-q6bc and qwen27b-tp3-q8-capacity never measured against 4096; Flash-Next not screened. (4) Historical comparison: met, VTP61 found no release regression so nothing historical applied (the separate 1-stream 6-bit gap in docs/evidence/2026-11-29-tp3-decode-2020.24-vs-2030.8 is a decode figure, unexplained, not a scheduler cell). (5) MRC08/MEN17 binding of old/current/candidate runtime and production-candidate gate: not established by these runs. (6) Merge on the 2.3 pin: the 2026-11-28 config change and this evidence.

2026-11-29 boundary/arrival screen (docs/evidence/2026-11-29-vtp59-boundary-arrival-screen, 2030.11.1, bf16_i8, shipped 4096 short setting against 2048, mirrored, TP3 q8 and TP2): 37 cells an arm all complete, no preemption. Throughput better in 23 (TP3) and 33 (TP2) cells, first-token maximum better in 33 and 35. Regressions: the longest single event gap rises in 30 and 29 cells (median 0.86->1.55 s TP3, 0.97->1.53 s TP2, largest 2.08 s), a cost the p95 budget used to choose 4096 does not see; p95 gap over +10% in 5 TP3 and 3 TP2 cells (worst TP3 4097x8 24.9->41.5 ms); TP3 1024x6 1024-output -12% (weak: control repeats differ 15%). Short beside long improves on both. No config changed; the stall is for the lead/owner to weigh. Also: the warm shared-prefix pass had no prefix-cache hit in any arm (cause not examined). Flash-Next effective scheduler values collected for flashnext-4gpu and flashnext-tp2xtx. Remaining against acceptance: (1) other Flash-Next layouts' bring-up values not collected; (2) the screen has no concurrency 2/6 boundary cells, page or speculative-row boundaries, session-limit or KV-pressure cells; (3) qwen27b-tp3-q6bc and qwen27b-tp3-q8-capacity need no 4096 run for the acceptance text: they keep 2048, no setting of theirs changes, and 4096 was already rejected on the long q8 layout; (4) quality was scored 2026-11-28 with fp8 KV, not repeated with bf16_i8; (5) MRC08 (pending) and MEN17 (pending) do not bind old/current/candidate runtime and workload, and 4096 shipped without that gate. The item cannot close on this evidence.

2026-11-29 owner decision, after seeing the 2048 against 4096 figures for both layouts (finish time and first token against longest pause): "It seems like 4096 is ok". The shipped 4096 step stays on the TP3 q8 and TP2 short configs; the longer single pause is accepted for them. This settles the regression found by the 2026-11-29 boundary/arrival screen only; configs at 2048 are unchanged, and the other open items (quality with bf16_i8, uncovered boundary cells and Flash-Next layouts, the MRC08/MEN17 gate) remain.

- 2026-11-30 bf16_i8 quality of the shipped 4096 step against 2048 passes the 27B thresholds on TP3 q8 and TP2 (docs/evidence/2026-11-30-vtp59-bf16i8-quality; one score an arm, one sequence at a time).
- 2026-11-30 closed with a lead waiver: acceptance limited to the accepted 4096 default and its measured cases and bf16_i8 quality; remainder in VTP63. The unchecked acceptance criteria above were not met and are not claimed. The waiver is the lead's; the owner's acceptance covers the 4096 step.

## Change Log

- 2026-11-27T09:44:54.101057+00:00 (created-by): Created by agent
- 2026-11-27T09:45:22.314725+00:00 (state-transition): State: pending → in_progress
- 2026-11-27T09:51:15.313461+00:00 (updated-by): Updated: section:notes
- 2026-11-27T09:53:03.850531+00:00 (updated-by): Updated: section:notes
- 2026-11-27T09:59:08.618360+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:00:47.780286+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:08:15.236236+00:00 (updated-by): Updated: section:steps
- 2026-11-27T10:08:22.443495+00:00 (updated-by): Updated: section:validation
- 2026-11-27T10:08:29.661326+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-27T10:11:26.253821+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:17:55.733251+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:26:28.686503+00:00 (updated-by): Updated: section:notes
- 2026-11-27T10:53:41.556574+00:00 (updated-by): Updated: section:notes
- 2026-11-27T11:08:19.072053+00:00 (updated-by): Updated: section:notes
- 2026-11-27T11:47:13.447881+00:00 (updated-by): Updated: section:notes
- 2026-11-27T11:49:17.864160+00:00 (updated-by): Updated: section:notes
- 2026-11-27T13:31:22.876011+00:00 (updated-by): Updated: section:notes
- 2026-11-27T13:40:02.220162+00:00 (updated-by): Updated: section:notes
- 2026-11-27T14:10:04.816913+00:00 (updated-by): Updated: section:notes
- 2026-11-27T14:18:57.650130+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:13:21.107632+00:00 (updated-by): Updated: section:notes
- 2026-11-27T20:17:48.556882+00:00 (updated-by): Updated: section:notes
- 2026-11-27T20:33:02.555776+00:00 (updated-by): Updated: section:notes
- 2026-11-27T20:37:47.239009+00:00 (updated-by): Updated: section:notes
- 2026-11-27T21:55:50.811578+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4755
- 2026-11-27T22:07:00.818690+00:00 (updated-by): Updated: section:notes
- 2026-11-27T22:28:39.893257+00:00 (updated-by): Updated: section:notes
- 2026-11-27T22:32:10.251009+00:00 (updated-by): Updated: section:notes
- 2026-11-27T23:02:04.520679+00:00 (updated-by): Updated: section:notes
- 2026-11-27T23:02:26.141517+00:00 (updated-by): Updated: section:title, section:acceptance_criteria
- 2026-11-27T23:06:55.884757+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:38:00.200883+00:00 (updated-by): Updated: section:notes
- 2026-11-29T05:24:21.380812+00:00 (updated-by): Updated: section:notes
- 2026-11-29T07:03:15.498239+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:45:51.992354+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:45:57.060400+00:00 (state-transition): State: in_progress → completed
