# Radiance light harness ladder

Date: 2026-12-03. **DESIGN ONLY; not implementation or card-run proof.**
This compact copy retains the evidence-gate table and calibration contract from
section 2, summarizes section 3, and preserves both section 4 handoff/slice tables
of the GW light kernel harness ladder design. The original is a scratch design;
this portable copy is the discoverable repository reference, not a second plan.

`[READ]` means a cited source statement, not independent runtime verification.
`[PROPOSED/UNVERIFIED]` means a design, forecast or capability not demonstrated.
All future filenames, commands and acceptance entries below are proposals unless
explicitly marked existing. In particular, H01–H18 are proposed bounded slices,
not completion receipts. Existing interfaces and limitations are listed in the
[lab ladder](../../tools/lab/radiance/README.md#light-harness-ladder-l0-to-l4).
KAB01 and RCS27 own the implementation and affected-row qualification; existing
MEN17/release owners alone promote or retire. No new executor, registry or
qualification store is authorized by this document.

## 2. The ladder — evidence gates, not a new qualification authority

[PROPOSED/UNVERIFIED] The following contract extends KAB01 and RCS27, not five competing runners. L0 can reject without a card; L1–L3 use a single matched BDF whenever possible; L4 is exceptional. An L0 device prerequisite is not card-free merely because it is called a selftest. All device correctness remains required before a speed claim.

| Level | Question and evidence | Decision/escalation |
|---|---|---|
| L0 offline | Can the code build, is the row declared for the actual ABI/architecture, are operands, layout inverse, launch geometry, redzones and refusal contracts correct? CPU reference vectors, fixture/shape parser tests, static resource records, deliberate faults, source/build/ABI hashes, coverage/refusal matrix. | Reject build or oracle failure; resource-only is diagnostic. Escalate only complete affected-case manifest and independent oracle spec, with candidate binary staged, to L1 for GPU correctness. |
| L1 one logical op/cell | Is candidate legal, checked and plausibly fast for identical inputs? Checked native --all-rows --bench report plus bounded timing-only repeats, matched cold/warm policy; per-batch event times, A/A spread, median/IQR, convergence, margins, executed row. | Reject divergence, refusal where required, absent/nonconverged case or credible loss. Keep plausible winner or equivalence candidate; repeat inconclusive noise rather than escalate. L1 synthetic MoE shape alone cannot retire legacy. |
| L2 actual-route replay | Does benefit survive observed route histograms, expert skew, tails, mixed expert class, activation conversions, gate/up→gated quant→down→reduce chain? Per-case fixture and coverage hashes, issued row/projection and whole-chain device times; weighted p50/p95 and worst required cell. | Reject chain loss or correctness loss. Match real shape, dtype, role/phase/arch, route and footprint; do not extrapolate from uniform/Zipf replay. Advance legacy migration candidates to L3; pure native change with no legacy comparator may skip L3 only with documented scope and same native baseline. |
| L3 matched legacy microbench | Is the candidate no worse than the optimized existing implementation on the same L2 fixture, operands, cold/warm and output contract? Side-specific actual kernel names, checked logical mapping, per-cell plus whole-chain timing, error budget and joules/op. | Decide reject, tune, or shortlist. No L4 for a demonstrable material loss, missing comparator, wrong layout or unchecked case. If uncertainty overlaps threshold, repeat L3 or explicitly hold; do not interpret lack of significance as equivalence. |
| L4 finalist integration | Does selected native provider actually execute in serving; are output quality, step timing, overlap, mailbox behavior and power preserved? Independent owner release/quality receipts, exact config, ABBA fresh processes, served workload and actual per-rank issue/activation; paired TTFT, ms/step, tok/s, acceptance, p95/p99, energy. | Only final row/provider combination per affected architecture/workload, or a documented integration defect that cannot be isolated. Never use L4 to search variants. RCS27/MEN17 and existing owner alone promote/retire. |

[READ] The benchmark skill requires ABBA, isolation, activation and work equivalence. RCS27 and the qualification design require exact evidence and bounded leases; native plugin library order is absolute, not speed ranking.

[PROPOSED/UNVERIFIED] Noise-derived noninferiority gate (retain any independently approved stricter product SLA). In same BDF/power/clock/fixture/cache regime, run A/A interleaved matched fresh-process blocks before A/B. For each required cell and whole chain, dAA=log(tA2/tA1); derive x_log from a pre-registered upper quantile of abs(dAA), using conservative order-statistic/bootstrap upper confidence bound and enough independent blocks to estimate it. Pilot 6 paired blocks is only a starting point; quantile estimation may require more, not a magic pass count. Freeze calibration before comparing B; x=exp(x_log)-1. Reject drifting A/A (signed trend or thermal strata mismatch), unconverged results and noise above owner-approved measurement resolution; never inflate x to admit B. If resolution not approved or sample inadequate: INCONCLUSIVE. For ABBA/BAAB blocks define d=log(tB/tA), use paired block estimates and one-sided upper confidence bound U (bootstrap blocks, not launches); allow L4 only if U <= x_log for every required comparable cell and chain and all correctness gates passed; if owner requires improvement, U < -x_log. Lower bound > x_log is material regression. Separate energy bounds with same A/A method; no arbitrary fixed speed threshold. Show per-cell, route-weighted totals and unweighted tails; a mean cannot conceal mandatory-cell loss. Record familywise handling for multiple required cells (simultaneous block bootstrap or conservative multiplicity correction); decide policy before measurements. Keep A/A and A/B source records, confidence method, effective n, bounds, status and reason. Do not reuse calibration across arch/thermal or artifact changes without exact compatibility. [READ] Existing comparator uses abs(log(Aagain/A)) and flags unverified timings (kbench_ab.py); this proposal strengthens it rather than discarding it.

## 3. Missing tools — implementation design

[READ] Existing `kbench_ab.py` resolves native home/build and kernel libraries,
joins exact row identities, runs timing-only, and optionally repeats A. Its
nonempty-report resume behavior requires inspecting failed-child receipts.
`kbench_step.py` estimates graph-weighted work; it does not measure issued routes
or chain wall time. RKB fixtures contain seeded operands/reference samples,
not raw route/activation capture. The worker's v3 captures and replay provide
an existing legacy anchor; FAST identity alone is not an independent oracle.

[PROPOSED/UNVERIFIED] Extend those owners, not a second runner:

| Seam | Proposed contract | Required verification / refusal |
| --- | --- | --- |
| 3a. Existing KAB01 driver | Versioned side manifest for native libraries, build-receipt locator or legacy adapter; allowlisted argv/environment, artifact/library/ABI/compiler hashes and ordered hierarchy. Explicit reviewed 1:1 logical-cell map retains actual native/legacy names. Checked report linked to timing by exact cell/fixture/provider; paired ABBA/BAAB and completed-receipt-only resume. | Reject wrong operation, token/sorted domain, dtype/layout, duplicate mapping, stale artifact, failed/missing/nonconverged coverage. Same event timer, cold footprint and warm/setup policy; no speculative name normalization or automatic promotion. |
| 3b. Real-route L2 fixture | Proposed `kbench_route_fixture.py` decodes recorded v3 capture plus frozen metadata/rank/role/issue. Versioned typed manifest and bounded binary planes with lengths, offsets, endian and hashes; canonical seeded weights/activations and independently checked layout inverses. Preserve route order, repeated/zero experts, weights, mixed classes, tails, sorted/inverse indices and refusals. | Start with one W4 projection/capture; verify actual native input/route hash. Keep generated weights distinct from captured activations. No production prompts/weights in git, pickle or fabricated RKB. If exact layout cannot be reconstructed, BLOCKED. Native route override through managed patch or actual ABI adapter remains unverified. |
| 3b. Legacy L3 adapter | Proposed opt-in `legacy_lane_bench.hip` and host-safe `legacy_lane_bench_contract.h`, including unchanged production lane headers with matched flags/ISA and exact launch geometry. No Runner, model container, worker main, scheduler, SHM transport or alternate provider. Time launch and serial chain separately. | Validate offsets, bounds, alignment, K/N, routes, parts, guards, LDS/occupancy and production fallback/refusal; anchor actual bytes/variant on worker replay plus independent scalar/libref oracle. Compare same-format kernels separately from BF16-boundary chains including conversion. Never relax numeric bounds to admit speed. Retire temporary adapter with legacy at H5 after owner preservation signoff, keeping evidence and reusable native tests. |
| 3c. Energy telemetry | Reuse read-only hardware/stress collectors and existing power transaction owner; record matched BDF/profile/readback/clocks/thermal state and monotonic/UTC sensor samples. Prefer validated energy-counter delta, else covered trapezoidal board-watt integration; batch short ops. Report gross and optional matched-idle-subtracted J/op, scope, units, completed calls and raw hash. | Counter reset/wrap, missingness, cadence, boundary interpolation, clock drift and sampler overhead need tests/A/A. Missing or undersampled energy is unavailable, never zero. No harness power writes or board-to-wall energy inference. Device sensor support remains unverified. |
| 3d. Evidence emitter | Proposed shared `--emit-evidence RUN_ID` publishes atomic per-cell partial/final receipts, manifests and sorted raw hashes under the work root; reviewed compact proof uses existing `bigcherry.core.paths.evidence_dir`. Bind exact source/build/ABI/device/profile/fixture, expected/executed/missing/refused cells, margins/convergence, paired bounds, mapping, telemetry and costs. | Existing RCS27/campaign receipts consume proof; no new database, automatic publication or activation. Keep large raw captures/telemetry outside git with durable retrieval/digests. No credentials, host paths or raw request text in compact proof. Partial/failure remains durable and nonpass. |
| 3e. Run-budget estimator | Proposed card-free `kbench_ab.py budget` uses measured probe/history by geometry/architecture, check/A/A/ABBA counts, process/warm/setup/copy/cooldown/restore costs and lead buffer. Separate CPU build wall minutes, elapsed wall minutes, sum of physical card-minutes and production outage. L4 includes fresh loads each arm. | No observations means unknown or explicitly labelled scenario, not measured cost. Board kWh = sum(card-minutes × mean board W) / 60000; power must come from scoped receipts. Probe worst expected cell, stop before expiry and reconcile forecast with actual. No promised universal sweep duration or assumed avoided L4. |

[PROPOSED/UNVERIFIED] Required cohorts include observed W4 prefill boundaries,
small decode and 9–32-token windows, both projections, mixed expert widths,
protected BF16 refusals and actual per-architecture coverage. IQ2 uses the existing
checker and native reference/candidate on supported hardware; do not invent a
legacy comparator. Separate same-E4M3 comparison from a common-BF16-boundary
conversion chain. Independent scalar/reference checks, nonfinite handling,
all packed E4M3 codes, guards and mutation controls precede speed claims.
Weighted sums estimate work; only a measured serial-chain event interval is a
chain timing, and neither represents concurrent serving wall time.

## 4. Delegation and bounded implementation slices

[READ] RUM16 requires independent review; RCS27 and the qualification design
separate compilation, device qualification and release acceptance.
[PROPOSED/UNVERIFIED] The following ownership and slice tables are handoff design,
not authorization to launch agents or devices. The lead owns budget, cohort,
power and production stop/restore scheduling. Codex or the lead runs full-engine
finalists only in a lead-scheduled lease. Host work masks devices; build off-card,
use isolated build directories and avoid heavy compilation during measurement.
Independent reviewers check exact diffs, source-derived expectations, negative
controls, identities and partial receipts. A 40-minute cap means checkpoint,
not a promised completion duration.

[PROPOSED/UNVERIFIED] Build, review and execution ownership:

| Tool/level | Build owner | Independent review | Execution / handoff |
|---|---|---|---|
| L0 unit harness/oracles and fixture validators | local 27B for parser/tests; Codex for numerical semantics and HIP compilation | GPT/Codex arithmetic and coverage | local no card; hand off exact composed source/build hashes, expected cells, refusal tests |
| L1 KAB01 v2 side resolver, pairing, compare | local 27B host Python/tests; Codex for native timer patch if needed | GPT/Codex identity/statistics | local fake/plan; Codex one-card pilot only under lead lease; raw checked/timing reports |
| L2 exporter + native route injection | local 27B exporter/schema and tests; Codex ABI/replay seam | GPT/Codex fixture/operand/route validation | local compile/fake; Codex one-card pilot; fixture manifest + plane hashes + expected chain |
| L3 legacy benchmark | Codex thin HIP adapter and geometry/oracle; 27B host contract tests/docs | GPT/Codex exact launch and H5 scope | Codex under lead lease, no model; baseline fidelity receipt separately using current worker |
| Power, evidence, estimator | 27B pure math/schema/writer; Codex sampler/lease binding | independent GPT/Codex security/energy review | local fake samples; Codex card telemetry; lead decides power profile, no harness writes |
| L4 existing step A/B / release | Codex prepares existing owner recipe | independent GPT/Codex F5 and parity review | Codex in lead-scheduled window (lead may supervise); no Claude GPU; existing MEN17/RCS27 receipts |

### Ordered 40-minute slices

[PROPOSED/UNVERIFIED] All commands prospective unless explicitly existing.

| Slice | Owner, files/implementation | Acceptance and review | Card |
|---|---|---|---|
| H01 | 27B: kbench_ab.py + tools/tests/lab/test_kbench_ab.py; v2 side resolver with v1 compatibility, digest libraries and planned build-id using existing owner | pytest test_kbench_ab.py; mixed types, invalid/duplicate labels, ABI/path/env mismatch red tests; GPT identity review | none |
| H02 | 27B: kbench_ab logical mapping and cells.json schema/test fixtures | same test; exact native join unchanged; reject duplicate map, wrong token/sorted/dtype, unplanned/missing case; independent semantic review | none |
| H03 | 27B: paired blocks, convergence receipt, A/A-derived bounds and resume fail-closed | synthetic AA/ABBA drift, outlier, underpowered and failed nonempty report tests; pytest same; GPT statistics review | none |
| H04 | 27B: kbench_route_fixture.py + tests/lab/test_kbench_route_fixture.py; v3 capture decoder, typed manifest, checks | pytest new file with miniature capture, malformed lengths/overflow, invalid offsets, zero expert and deterministic digest tests; GPT security/schema review | none |
| H05 | Codex: host reference and layout adapter tests; W4NL64 E4M3 projection, mixed classes/parts, TK04 code/denormal | scalar vector expected values and fault injection, all 256 codes, redzones/refusal, roundtrip on miniature fixture; independent oracle review | none |
| H06 | Codex: legacy_lane_bench_contract.h, legacy_lane_bench.hip and opt-in build target; W4H2 one projection first | cmake/ninja target legacy-lane-bench with masks; --describe/--validate-only, malformed geometry exits nonzero; diff vs Runner args, no executor linkage | none |
| H07 | Codex: extend adapter to down, OutputLane, Quad16; geometry/caps; launch-only tests and raw receipts | build for gfx1030 + applicable gfx1100; verify template arguments and grids per production source; host test gemv_geometry, negative K/N and LDS; independent HIP review | none |
| H08 | Codex: lane quant + reduce chain, minimal typed Request metadata, no IPC; host oracle | compile, CPU tests with dropped/weighted routes and mixed width; no worker/server dependency or production changes; GPT review | none |
| H09 | Codex: minimal native replay route override/managed patch or native ABI adapter; one actual route fixture | compile target only; host fake fixture roundtrip and input hash, independent row/shape selection test; no direct editing composed tree as production change; GPT ABI review | none |
| H10 | 27B: kbench evidence emitter and schemas, --emit-evidence, estimator pure math | pytest new test_kbench_evidence.py (atomic partial, hash mutation, no secrets/path leaks, missing evidence, unit conversion); review existing owner paths | none |
| H11 | 27B + Codex separate sub-slices if needed: shared power telemetry adapter, use existing unit_stress collector and gpu_power.read_state | fake timestamped samples, interpolation/wrap/reset/missingness, units and clock drift tests; pytest test_unit_stress.py/test_power_probe.py plus energy tests; GPT power review | none |
| H12 | Codex: docs and fixture pilot prep, scripts README/TOOL_DISPOSITION/benchmark skill, RCS27/KAB01 integration; reviewed plan not second catalog | read-only plan, all build digests staged, one capture / one case, estimate using recorded probe history, expected failures; independent F5 review | none |
| H13 | Codex: one-card L1 native AA + checked pilot of W4 supported cell, one op and matched flush regimes | existing probe then checked --bench --all-rows and v2 ABBA; raw wall time, actual provider/row, AA confidence and telemetry; stop if fail/over budget; GPT review | lead-scheduled one BDF |
| H14 | Codex: L3 W4H2 anchor vs legacy --replay-sweep existing capture on correct arch; compare same-format GU and down, independent oracle | verify inputs/outputs and selected launch, guard bytes, measured calibration; FAST hash alone insufficient; worker/model anchor budget separately (no full engine) | lead-scheduled card |
| H15 | Codex: one real-route L2/L3 W4 prefill cell, compare OutputLane/Quad16/native; cold+warm, shape/route hash | same logical input, checked outputs, observed route tails, paired timings/energy; reject unsupported native route | lead-scheduled gfx1030 if available |
| H16 | Codex: expand W4 decode/prefill per affected arch, no variant search on full engine; each family/arch its own 40-min slice | required-cell and chain gate per §2; budget cap; independently review per-cell shortlist or block | lead-scheduled per arch |
| H17 | Codex: IQ2/RUM22 and custom/native tuning pilot with existing checker and native L2, exact provider | use ggml-row-check with CHECK_ONLY_FREE=1 before lease then checked row replay, true decode band/tails; no nonexistent legacy comparator | lead-scheduled gfx1100 |
| H18 | Codex: final H3/H4a integration under F5, actual issued row and quality/transport, H6 later existing gate | existing owner ABBA and rollback/health; each workload/arch its own budgeted window; H5 only after independent preservation signoff | lead-scheduled full layout |

[PROPOSED/UNVERIFIED] Each slice hands off source/pin/diff, compiler/build digests,
masked-host test commands/results, fixture hashes, expected/refused/missing cells,
review verdict and next gate. Device plans require immutable artifacts, exact
physical card/architecture/profile, finite per-op deadlines, expected cells,
lead-approved card-minutes/energy/outage, rollback and raw receipt retrieval.
No GPU use or qualification is demonstrated by these tables. L4 remains required
for actual issue, scheduling overlap, contention, transport and independent
quality; **never use L4 to search variants**. H5 deletion follows preservation
and integration signoff, not an L3 shortlist.

[READ] Maintained source references:
[lab tools](../../tools/lab/radiance/README.md),
[benchmark guidance](../../.claude/skills/bigcherry-benchmark/SKILL.md#radiance-engine-and-libr3-ab-served-configs),
[tooling policy](../reference/tooling/TOOLING.md),
[disposition authority](../reference/tooling/TOOL_DISPOSITION.md),
[qualification design](radiance-kernel-group-qualification.md),
[enhancement parity](radiance-enhancement-parity.md),
[KAB01](../planning/completed/run-kernel-ab/KAB01.md) and
[RCS27](../planning/completed/build-radiance-components/RCS27.md), superseded by KSR05.
