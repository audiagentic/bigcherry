# Radiance lab operations

Start with the [Radiance runbook](../../../docs/reference/engines/radiance/RUNBOOK.md) for production/lab source composition, native serving, layouts, and admission/refusal contracts. The lab source is **production plus evaluated fixes and explicit experiments**; the validated remote-MoE hand-off is already in production. Build without a hand-off experiment:

```sh
PYTHONPATH=tools python3 -m bigcherry build --lane radiance:stock:linux-radiance
```

`lab-build.sh` provides `rad_build LOG` to sourced lab scripts. It reuses builds only for matching recorded engine/config trees and ROCm SDK, requiring both the engine and helper binaries. For development serving from this build, use native `bc-serve serve CONFIG --configs DIR --engine-binary BUILD/bin/radiance --site SITE --model-root ROOT --run-dir RUN`.

## Gate E: a release's install, start, canary and stop

```sh
# Waits for the release's three assets, installs into a fresh root, verifies, starts flashnext-4gpu and
# qwen27b-tp3-q8 (one short GPU lease each), runs the canary, stops, prints one result line, deletes its temp files.
bash tools/lab/radiance/gate-e.sh bc-radiance-2020.11.2 --wait --result gate-e-result.txt
```

The line has the Gate E evidence table's columns (release, archive id, flashnext start seconds, qwen27b-tp3-q8 start seconds, PASS or FAIL with reasons). See `gate-e.sh` for the checks.

## CI-seeded ccache (BU01)

A successful **main** Radiance CI build publishes a two-day `radiance-ccache-main` artifact. It includes a compiler fingerprint, compressed ccache entries and `SHA256SUMS`. To use it before a branch kernel edit/build:

```sh
# Requires GitHub CLI access to this repository, ccache, GCC/G++ 14 and ROCm.
bash tools/lab/radiance/seed-ci-ccache.sh
# Or choose a particular successful main build:
bash tools/lab/radiance/seed-ci-ccache.sh --run-id RUN_ID
```

The importer refuses a non-main run, a bad archive SHA-256, an unsafe archive member or any mismatch in the exact host/HIP/ccache executable hashes, ROCm version, or recipe files. **A refusal is not a cache hit**; install the same toolchain as the CI image (or build in that image) before retrying. No branch PR compiler objects are published as main cache artifacts. Imported files live only in `BC_WORK_ROOT/.ccache`. The lab `rad_build` function sets `CCACHE_BASEDIR` to the checkout, `CCACHE_NOHASHDIR=true`, and `CCACHE_COMPILERCHECK=content` to match CI. It resets ccache statistics before a real compile and appends `ccache -s` to the build log after it, so hits, misses and elapsed build times can be measured on the same source edit.

For offline verification, `python3 tools/lab/radiance/ci_ccache.py import --source ARTIFACT_DIR --work-root WORK_DIR` accepts a previously downloaded artifact with the same validation. It never downloads an engine runtime or substitutes a binary. The `rad_build` source-tree cache check remains independent; an edit to engine/config always requires a build. Measured CI-to-lab hit rate and under-10-minute target remain to be established on a matching toolchain.

## Verified release bundles (BU01)

A Radiance release's runtime bundle is made by CI: the release workflow builds the tag, verifies the bundle and attaches it with its receipt (`<bundle>.receipt.json`). `pin-release` records the release and its notes; it does not build or upload a bundle.

```sh
# The newest published release, using GitHub CLI and the configured ROCm SDK:
bash tools/lab/radiance/fetch-release-bundle.sh
# A specific release:
bash tools/lab/radiance/fetch-release-bundle.sh --tag bc-radiance-1160.0.0
```

The command downloads the release's CI bundle and its receipt and verifies the archive digest, the receipt's source trees, the entire runtime file manifest, source/config tree identity, compiler platform version and the recorded engine executable. It extracts into a staging directory and atomically moves the validated files under `BC_WORK_ROOT/builds/<source-slice>/<plan>`; `rad_build` then reuses it without compiling. A missing asset, digest mismatch, SDK drift or branch changes means **no prebuilt binary is trusted**: the wrapper falls back to `rad_build` and logs the compile to `artifacts/logs/manual/bu01-fallback-build.log`. Unlike `rad_build` itself, the fetch command requires a network connection and GitHub CLI credentials. It never replaces an existing build-store directory.

## Launch and quality

The retired shell launch path is not an entrypoint. Hold the exclusive GPU lease for the **entire** native session, including measurement and verified shutdown. Start a named production configuration from an installed and verified release; for a local developer build supply all required native inputs explicitly:

```sh
BUILD=/absolute/completed/build
"$BUILD/radiance_home/bin/bc-serve" serve qwen27b \
  --configs engines/radiance/configs \
  --engine-binary "$BUILD/bin/radiance" \
  --site /absolute/SITE.toml --model-root /absolute/MODELS \
  --run-dir /absolute/RUN
```

The native owner performs fail-closed plan measurement on a cache miss, helper/engine admission, health, canary and power cleanup. Use `bc-serve status --run-dir RUN --json` or `bc-serve stop --run-dir RUN` for an owned detached session. `lab-env.sh` and `lab-build.sh` remain for unrelated lab build scripts, not as serving launchers.

For KL quality, use a native-arm job such as `27b-native-kld.json` with `PYTHONPATH=tools python3 -m bigcherry.campaign.benchmark --server-config tools/lab/radiance/27b-native-kld.json`. A campaign arm is a native arm (`serving` = `config` plus `native_config`, scored by `bc-serve quality` against a stored reference). The KLD jobs `helper-kld.json` and `helper-combine-kld.json` use the YAMLs under `native-arms/` (recipes in `native-arms.json`; `python3 tools/lab/radiance/native_arms.py --check` verifies them). The Python manifest planner and the layout serving blocks are removed; timed A/B jobs and the RHP20 KLD template were retired because native arms are quality-only.

## Comparative benchmark harness

Prefer the maintained `bigcherry ab-benchmark` for paired experiments. For a specialised engine/helper hardware bisect, follow the **structure**, not the host-specific paths, of the RHP11 C2 `run.sh` and `analyse.py` reference:

1. Pin **each arm** to a fixed commit in its own throwaway **detached worktree**. Never build from or reset the live slice worktree. Record the commit, build directory, source/composition and settings; clean up only the throwaway worktrees.
2. Build **all arms before acquiring the gpu lease**. Coordinate with concurrent build/measurement work using a **hold file**: the runner signals `builds-ready`, then waits while `hold` exists; the other owner clears it only when no build can overlap the measurement. Acquire the lease after the hold is cleared.
3. Rotate arm order (for example ABC/CBA/ABC); use equal workloads and temperatures, check each start/stop, and collect per-rep output, helper logs and activation counts. When isolating engine versus helper costs and the shared-memory ABI/layout is unchanged, **swap only the helper binary** between builds.
4. In the analyser, assert that **every arm has exactly one nonempty completion text SHA-256 hash and that it equals main's single hash**. Fail otherwise; an aggregate `all ok` line is not a correctness assertion.
5. Report **decode** (engine step ms and tokens/s) and **prefill** (TTFT or prefill tokens/s) **separately**, by stream count. Give medians, ranges, sample counts, per-position comparisons, and identified outliers. Occasional whole-rep stalls of about **+60% occur on main too**; explicitly identify/exclude stalled reps under a stated rule rather than treating them as a patch effect.
6. Bisect helper features **cumulatively** (add one component at a time), and use engine `--profile-ops` plus host `perf` to distinguish host scheduling from device time. Retain raw per-rep evidence and a summary of the caveats.

Do not copy the reference harness's absolute paths, device identifiers or mutable head selections into new runs. The benchmark skill (`.claude/skills/bigcherry-benchmark/SKILL.md`) describes the general attribution rules.

## Light harness ladder (L0 to L4)

Answer kernel questions with the lightest harness that can decide them. Build
and check offline first; reserve the full engine for finalists, run by Codex
or the lead under a lead-scheduled lease. **Never use L4 to search variants.**
The [compact ladder design](../../../docs/design/radiance-light-harness-ladder.md)
records the proposed gates and implementation handoffs, extending KAB01 and
RCS27 rather than creating another qualification authority.

`[READ]` means source-inspected existing behavior, not fresh runtime proof.
`[PROPOSED/UNVERIFIED]` means a design contract or missing implementation.
Commands below name today's interfaces; uppercase arguments are placeholders,
not a tested recipe for every architecture. Device stages require a lease.

| Level and question | TODAY — [READ] existing tool and command | [PROPOSED/UNVERIFIED] additions / limits |
| --- | --- | --- |
| L0 offline: build, scope, layout and refusal contracts? | `python3 tools/lab/radiance/unit_harness.py build --tree TREE --family FAMILY --arch ARCH --out BUILD_DIR`, with `unit_families.toml` defining families/support/coverage. `CHECK_ONLY_FREE=1 bash tools/lab/radiance/ggml-row-check.sh` runs the IQ2/router card-free stages with configured build/model metadata. | Build/resources and host tests do not establish device arithmetic. `--unit` is resource-only. Typed route-fixture validation and expanded independent layout/oracle coverage are proposed. |
| L1 one logical op/cell: checked and plausibly fast? | Native `rad-kbench --skeleton` / `--record` prepare fixtures; checked replay uses `rad-kbench --fixture FIXTURE --all-rows --bench --report REPORT`. `PYTHONPATH=tools python3 tools/lab/radiance/kbench_ab.py probe`, `run` and `compare` use the existing documented arguments below. `python3 tools/lab/radiance/unit_harness.py determinism BUILD_DIR --bdf BDF --repeats N` checks family selftests/hashes; `bash tools/lab/radiance/ggml-row-check.sh` adds the leased IQ2/router device check. | Native replay needs no model/server; device correctness/timing still needs a card. The A/B driver is timing-only, with optional A-again, not checked ABBA. Missing family selftest/replay stays inconclusive. Paired blocks and stronger calibration are proposed. |
| L2 actual routes and whole chain: does the benefit survive skew/tails/conversions? | Partial estimate: `python3 tools/lab/radiance/kbench_step.py GRAPH REPORT --rows ROWS --layers LAYERS --draft-passes PASSES` joins graph instances to timings offline. Existing worker `--replay` / `--replay-sweep` and `bash tools/lab/radiance/w4-replay-hash.sh` provide legacy capture anchors, requiring a card, worker and loaded model/experts, but no full server. | A route-fixture exporter and native route injection with checked whole-chain timings are proposed. Graph-weighted sums are estimates, synthetic routing is not real traffic, and concurrent durations cannot be added as step wall time. Worker FAST hashes alone are not an independent oracle. |
| L3 matched legacy microbench: no worse than the optimized legacy implementation? | H13a has one opt-in W4H2 gate/up cell with an offline oracle; device execution remains unverified. No common multi-cell legacy benchmark today. The W4 many-row OutputLane and quad forms are libr2's `moe_gemm_w4a8_rows` row; no stock fixture holds `w4nl64a8h` and `r4d_selftest` looks rows up by name, so its device check took a lab build (`docs/evidence/2026-12-06-rum26-w4-row/`). `r4d_selftest` is libr4d's own test; `rad-kbench` is the way to check a row of any library. The helper's GEMV launches are not native plugin rows reachable by `rad-kbench --kernels`. Existing worker replay remains an integration anchor. | Thin opt-in legacy lane microbench, exact logical cell mapping and matched L2 fixtures; same operands/layout contract, cold/warm policy, independent oracle, per-cell and whole-chain timing. No invented legacy comparator for IQ2. |
| L4 finalist integration: actual serving issue, quality, overlap and transport preserved? | Existing served A/B owner and recall tools: `python3 tools/lab/radiance/recall2.py BASE_URL --out RECALL_JSONL --sizes SIZES` (chat) and `recall.py` (completion). `bash tools/lab/radiance/lab-window.sh --help` documents stop/install/test/restore windows; `bash tools/lab/radiance/gate-e.sh TAG --result RESULT` checks installed release health on actual layouts. | Proposed, not yet usable: for a change confined to one kernel with identical output, one real engine start and a short prefill A/B in place of the full suite (`flashnext-parity.sh` has no prefill-only mode). The ladder's finalist receipt requires actual selected/issued provider, matched fresh-process ABBA, work equivalence and independent quality. Recall is narrow retrieval evidence; Gate E is release health, not performance parity. Full integration remains necessary for scheduling/transport effects. |
| Cross-level receipts, energy and cost | Existing run.json/logs/reports, unit-harness receipts and stress telemetry remain with their owners; raw artifacts stay in the work root, compact reviewed proof in `docs/evidence/`. | Shared evidence emitter, matched energy telemetry and run-budget estimator are proposed. Existing stress telemetry is not yet a paired per-op joules receipt; forecasts are not measurements. |

At every device level, show which row ran (a kernel trace, or the library's own line). Equal output hashes do not show
it: a row that handed every launch back to the old kernel still matched five of seven replays.

Escalate only with complete required-case coverage, exact artifact/ABI/provider,
architecture/role/phase/geometry and fixture identities, and independent checked
correctness. Missing, refused-required, failed, resource-only, timing-only or
unconverged evidence is a nonpass. L0 prepares the affected manifest and oracle;
L1 rejects illegal/losing cells; L2 tests observed routes and the serial chain;
L3 shortlists against a faithful legacy comparator. A pure native change may
skip L3 only with documented scope and the same native baseline. Integration-only
defects that cannot be isolated need an explicit L4 justification. Existing
RCS27/MEN17 owners alone promote or retire implementations.

**[PROPOSED/UNVERIFIED] Noise-derived escalation:** calibrate interleaved A/A
fresh-process blocks on the same physical card, power/thermal state, fixture and
cache policy before A/B. Freeze a pre-registered conservative upper bound on an
upper quantile of `abs(log(tA2/tA1))`; this defines the noninferiority margin,
never a hand-picked percentage. Reject drifting or inadequately sampled A/A,
and uncertainty above owner-approved measurement resolution; do not widen the
margin to admit a candidate. Use paired ABBA/BAAB block confidence bounds and
predeclared multiplicity handling across every required cell and whole chain.
Escalate only when the upper loss bound is within that calibrated margin (or
below its negative if improvement is required), with all correctness gates met.
Overlapping uncertainty means repeat at the current level or hold, not equivalence.
Keep stricter independently approved product SLAs. Native per-case convergence
and today's A/B/A spread are useful diagnostics, not this stronger gate already
implemented. L4 tests only the final row/provider combination per affected
architecture/workload under the scheduled lease.

## Kernel A/B before end-to-end A/B (KAB01)

Test proposed kernel changes first with tools/lab/radiance/kbench_ab.py on a
single recorded fixture, then run an end-to-end benchmark only for plausible
kernel improvements. Build both libraries before taking the GPU lease. The
caller holds the lease for the entire timing pass: this driver never acquires
or releases it and does not launch a server.

Provide sides.json with exactly two entries, a and b, each containing a unique
name, kernels (list or colon-delimited string), radiance_home or build_dir, and
optional env overrides. For a build directory, bin/rad-kbench and
radiance_home/ must exist. Example:

    {
      "a": {"name": "baseline", "radiance_home": "build-a/radiance_home",
            "kernels": ["libr3", "libref"]},
      "b": {"name": "candidate", "build_dir": "build-b",
            "kernels": ["libr3d", "libref"]}
    }

The caller must choose a finite, positive timeout in seconds for **each**
rad-kbench invocation. There is no default timeout. Use a one-case probe
under the caller-held GPU lease to measure one operation and size the full
run; the probe runs only side a, only one --op, and forces --max-cases 1:

    PYTHONPATH=tools python3 tools/lab/radiance/kbench_ab.py probe \
      --sides sides.json --fixture fixture.rkb --out probe-results \
      --device 0 --side a --op gemm_nt --timeout-s "$PROBE_TIMEOUT_S" \
      --seed 23 --bench-flush 256

The probe prints its wall seconds and Speed row count. It writes a per-op
report, logs, run.json and progress.log. It uses --timing-only and does not
perform a correctness check. After acquiring or continuing to hold the lease,
run the full A/B experiment from the repository root:

    PYTHONPATH=tools python3 tools/lab/radiance/kbench_ab.py run \
      --sides sides.json --fixture fixture.rkb --out results \
      --device 0 --op gemm_nt --op gemm_nt_q --seed 23 \
      --max-cases 4 --bench-flush 256 \
      --timeout-s "$PER_OP_TIMEOUT_S" --repeat-a

    PYTHONPATH=tools python3 tools/lab/radiance/kbench_ab.py run \
      --sides sides.json --fixture fixture.rkb --out results \
      --device 0 --op gemm_nt --op gemm_nt_q --seed 23 \
      --max-cases 4 --bench-flush 256 \
      --timeout-s "$PER_OP_TIMEOUT_S" --repeat-a --resume

    PYTHONPATH=tools python3 tools/lab/radiance/kbench_ab.py compare \
      results/baseline results/candidate \
      --again results/baseline.again \
      --graph graph.txt --rows 4 --out results/ab

One invocation is executed for each requested op on each side, in sequence,
followed by an optional repeat of the first side. Reports are written to
results/<side>/<op>.report.md, and repeat reports to
results/<side>.again/<op>.report.md. Each invocation has its own timeout;
failures and timeouts are recorded in run.json and do not stop later ops.
progress.log has one immediately flushed tab-separated line for each
finished invocation: side, op, wall seconds and exit code (or timeout).
Each operation also has its own stdout/stderr logs in its side directory.
The runner returns a nonzero status if any invocation in that pass fails.

Use --resume with the *same* fixture, binaries, side definitions, ops and
benchmark settings to skip existing **nonempty** reports; empty or missing
reports are retried. The timeout may be resized between attempts. A nonempty
report is skipped even if its earlier process failed: inspect run.json before
accepting it. Resume refuses conflicting run settings to avoid mixed evidence.
Comparison accepts either a single .report.md on each side (existing
behaviour) or a directory of per-op reports, including mixed forms, and
checks fixture provenance on **every** report. It explicitly lists operations
missing from either side, including ops absent on **both** sides when a
matching run.json provides the expected op list. Otherwise, supply repeatable
--expected-op flags to compare for an explicit expected set. Incomplete or
malformed reports fail closed.

The run uses --timing-only, which DOES NOT check correctness or produce
margins. Obtain checked rad-kbench --bench --report results separately under
the lease before interpreting a speed gain as a correctness-validated win.

The comparison reuses kbench_step.py speed parsing and graph matching.
Without --graph, the summary uses equal calls per matched case and says so.
With --graph, it uses actual graph instance counts at the largest timed
M/q_len step size not above --rows, excluding vision as in kbench_step.py.
It lists unmatched graph instances and all A-only or B-only rows. Different
kernel names, shapes and operand footprints are NOT joined speculatively.
The time-weighted B/A is sum(calls * B_us) / sum(calls * A_us).
Failed or vacuous cases cannot be wins. A/B/A noise is measured from the
per-case A vs A-again spread, never assumed from a fixed percentage.

Fixture recording is separate (rad-kbench --skeleton/--record). Keep raw
fixtures, graphs, run.json, logs, and reports in the measurement work root,
not in git. run.json stores exact child argv, explicit child environment,
wall time, exit code, and report path; its runtime paths are local by design.
Do not place credentials in side environment overrides. Use equal fixture,
seed, warm-up, flush footprint, filters and runtime policy on both sides.
An omitted flag uses rad-kbench's own default, so specify it to make a
measurement fully pinned.

## Native host scheduler/configuration screen (VTP59/VTP60)

Use the candidate's materialized source, independently expected source slice,
and serving component checkout. The launcher creates a private HIP-off
CMake/Ninja build and executes native CTest targets; it no longer accepts an
existing archive or parses its link command.

See scheduler_burst.py --help for the current source, expected-slice,
component-repo, output and prefix-path arguments. Output must be a new
directory outside both inputs. The component digest can be pinned explicitly.
Use the native bc_host CTest label for local repeat tests on the unchanged
build. A local rerun is not a new source-attested receipt.

Reuse upstream sched_test sim_burst_of_long_prompts for exploratory scheduler
sweeps, rad-tune for kernel variants, rad-kbench for replay and native diagnose
for measured serving costs. See docs/design/radiance-fast-qualification.md
section 10 for scope, limitations and remaining native extensions.

### Deterministic native scheduler screen

Use the native host launcher with `--native-sim` to stage the optional
test-only extension of Radiance's own `sim_burst_of_long_prompts`.
Run `scheduler_screen.py --binary <host-build>/tests/sched_test --costs
<cost-hypotheses.json> --output <screen.json>`. The input kind must be
`hypothesis-not-calibrated`, with named profiles containing SIM_DEC0,
SIM_DECR, SIM_PF0 and SIM_PFB. See VTP60 deterministic evidence for a
working input. The screen verifies output completion and trace continuity,
repeats each case, hashes ordered steps and emission records, and returns
nondominated policies across wall time, TTFT and emission gaps.
The first matrix uses fixed acceptance=2, synchronous bursts, no staging
or prefix cache and no age-dependent admission. All costs are hypotheses,
not a hardware prediction. Only compare real model/layout candidates on
the actual managed engine before production qualification. No global
default is selected by this tool.


## Unit harness determinism and card stress (lab-only)

Build a family from the **composed** source with `unit_harness.py build --tree
COMPOSED_SOURCE --family FAMILY --arch gfx1201 --out BUILD_DIR` (or
`--arch gfx1100`). The build and resource comparison require no GPU.
For `gdn_state`, the linked family must contain both the recurrent kernel
and its `r4d_keyed` support unit. An old build from a previous
`unit_families.toml` fingerprint is invalid; rebuild rather than reuse it.

Under an **already-held** `agent-lease acquire gpu` (and the platform's
correct `BC_WORK_ROOT`, `ROCM_PATH`), execute:

```sh
python3 tools/lab/radiance/unit_harness.py determinism BUILD_DIR \
  --bdf 0000:BB:DD.F --repeats 5
# Optional: --compare OTHER_BUILD_DIR/determinism.json
```

Determinism runs independent selftest processes on the same **physical**
BDF and architecture and saves `determinism-run-NN.log` plus
`determinism.json` before and during the run. Missing/duplicate/changed
UNITHASH cases and every selftest oracle failure are nonpasses; a cross-arch
comparison is informational. At least one hashed case is required. A second
determinism invocation needs a fresh build output directory.

Card stress repeats the same tested selftest cases concurrently. Assemble a
same-architecture suite of **fresh** build directories (IQ8R/I8A8 GEMM,
prefill/decode attention, GDN scan/state and norms are useful); start with a
new evidence directory:

```sh
python3 tools/lab/radiance/unit_harness.py stress STRESS_OUT \
  --bdf 0000:BB:DD.F --minutes 10 --workers 3 \
  --min-mean-power-fraction 0.60 \
  --build IQ8R_BUILD_DIR --build I8A8_BUILD_DIR \
  --build ATTN_PREFILL_BUILD_DIR --build GDN_SCAN_BUILD_DIR \
  --build ATTN_DECODE_BUILD_DIR --build RMSNORM_BUILD_DIR
# Add --reference STOCK_STRESS_OUT/stress.json for a matched candidate arm.
```

Alternatively `STRESS_OUT` may itself contain one-level-deep family
`build.json` directories. `--workers` controls the concurrent child count;
without it the count derives from the suite and CPU count. The selected
GEMM shapes are taken from the family policy, not invented dimensions.
In ordinary (non-hammer) mode every process still runs its kernel's selftest **oracle**. The first
completed digest per case is the within-arm baseline; optional stock
reference hashes are compared on **every** iteration. Stock reference
requires the same physical BDF, architecture, families and artifact
fingerprints, plus readable zero-voltage/shader offsets and the factory
power cap. These readbacks do not prove every factory clock setting:
check the approved power owner's stock receipt. A mismatch, failed oracle,
process crash, missing case, drifted power controls, unavailable initial
power telemetry or inadequate completed coverage is NONPASS. A run with no
other errors but with mean board-power fraction below the **required
operator-selected threshold** is instead INSUFFICIENT_LOAD (also a nonpass).
Logs are kept per process and
`stress.json` is updated incrementally. At least two *complete* iterations
per case are needed even for a PASS; a deadline-aborted process is not
accepted as an iteration. `stress-telemetry.jsonl` records timestamped,
read-only hardware observations, including raw sensor names and unavailable
statuses (power, clocks, temperatures, voltage where exposed). No sysfs
writes or power changes are performed by this tool.

A card-safe preflight is `python3 tools/tests/lab/test_unit_harness.py`
and `python3 tools/tests/lab/test_unit_stress.py`. Neither test needs a GPU.
**Do not treat a stress PASS as an undervolt qualification unless a matched
known-bad control reliably produces a NONPASS.** Power profiles must be
applied/owned/restored by the platform's existing approved transaction
owner, under the same card lease; `bc-serve serve/start` can apply a
profile while launching a model, but is not a generic profile-for-child
wrapper. See PWR15/PWR16 for ownership and RDNA4 offset constraints.

### Sustained kernel hammer for power qualification

For undervolt-sensitivity testing, use `--hammer` instead of repeatedly
starting a selftest. Hammer mode runs **one process per family**, allocating
a large real-kernel fixture once and issuing continuous launches on its
stream. The host does not run an oracle or synchronize inside a batch.
The existing event-based timing estimates launch time, and the queue depth
is `ceil(target_check_seconds / measured_launch_seconds)`, not a fixed K.
Every batch then synchronizes once and compares the output's 64-bit
fingerprint against the first launch; the report includes the queue
depth, launches, elapsed time and first mismatch time (seconds from
the hammer loop; a mismatched stock baseline is recorded at 0 s).

The four supported concurrent families are `iq8r` (group-256 tiled GEMM
using the existing largest tail shape), `i8a8` (tiled GEMM from the
existing replay matrix), `attn_prefill_i8` (Q=512, context=12000) and
`attn_decode_i8` (Q=8, context=4096), with the latter two matching
existing selftest geometries. These kernels do not intentionally mutate
their source state; GDN recurrent updates require separate state-reset
and replay rules before adding any GDN hammer fixture. There is no
fallback to a light selftest for an unsupported family.

Build these four families afresh after updating the harness or its
policy. The artifact fingerprints are checked at start/finish, and a
selftest without the hammer entry is rejected in preflight. Use one
output directory per family. Example under an **already held GPU lease**
for the same physical BDF:

```sh
python3 tools/lab/radiance/unit_harness.py stress STOCK_HAMMER_1   --bdf 0000:BB:DD.F --minutes 10 --workers 4 --hammer   --check-seconds 1 --calibrate-iterations 64   --min-mean-power-fraction 0.60 --telemetry-seconds 1   --build IQ8R_HAMMER_BUILD --build I8A8_HAMMER_BUILD   --build PREFILL_I8_HAMMER_BUILD --build DECODE_I8_HAMMER_BUILD

# Stock repeat: same arguments and builds, different output, plus:
#   --reference STOCK_HAMMER_1/stress.json
# Profile arms: same duration/geometry/threshold/calibration, reference stock.
```

R9700 pwr-phase model-serving observations were approximately 193–212 W
at stock decode/prefill with a reported 300 W cap. An operator-selected
`0.60` threshold therefore requires 180 W mean as a conservative first
load gate. This is **an evidence-derived example, not a default or full
stability qualification**. The previous stress loop averaged 25 W and
peaked at 58 W and was too light to qualify an undervolt. Check mean and
peak watts, their cap fractions and clock telemetry. If the mean is
below the selected threshold with no other failures, the verdict is
`INSUFFICIENT_LOAD`, not PASS. Telemetry and per-worker logs persist;
the tool never writes power settings.

Experimental rhythmic bursts, ordered single-stream step fixtures and
PCIe transfer pressure are documented in [UNIT_BURST.md](UNIT_BURST.md).
These do not replace the model-level positive control.

The separate `gdn_state` selftest requires the GDN chunk-scan support
unit as well as `r4d_keyed`: the chunk-scan unit defines
`r4d_gdn_dims`, which is read by the recurrent update's
`gdn_dims_ok`. Without it the selective build stubs this void
function, dimensions remain zero, and the kernel returns
`RAD_E_SHAPE` (`rc=-1`). Rebuild this family too before validating
its stock numeric cases.

## ggml expert and scored-router rows on gfx11 (RUM22 S1)

`ggml-row-check.cpp` and `ggml-row-check.sh` check libr3's IQ2_XXS expert row (`moe_gemm_ggml_qk256_gemv` and `_tiled`, DeepSeek's gate_up and
down geometry, 384 experts, top 6) and its scored-router row (`router_scored_topk_f32`, `sqrtsoftplus`) on one gfx1100 card through the plugin's
own ABI. Question: are the rows libr3 now compiles in (the `r4d_declaration.cmake` fix) correct on RDNA3? Inputs: a lane build with the rows in
`radiance_home/kernels/libr3.so`, the DeepSeek IQ2 container named by `MODEL` (read with `rad-info` for the expert geometry, the expert count and top-k, and the router scale: no model literal lives in the runner; the weights themselves are not read), seeded inputs. Outputs: `$BC_WORK_ROOT/runs/rum22-ggml-row-check/<stamp>/` (`summary.txt`, `rows.txt`,
`selftest.txt`, `run1.txt`, `run2.txt`, two hash files). Runtime: the card stage takes a per-card lease on the host's first gfx1100 (`--ttl 45m`),
holds no model and never touches power. Safety: read-only on the build, writes only its output folder and a per-digest build under
`$BC_WORK_ROOT/builds-rum22/`; no loop kernels, a 30-minute `timeout` per run. Owner: bigcherry. Disposition: TRANSITIONAL, retired with RUM22 S1.

Card-free stages that run on any machine with the build: `--rows-only` (lists the required rows in the plugin, exit 3 if one is missing: the shipped
libr3 before the fix fails it), `--selftest` (the checkers against hand-computed dequant values, a known-good f32 evaluation and deliberately
corrupted outputs), and `--fake` (the whole pipeline against a host stand-in, with `--fake-fault N` flipping one output bit). `CHECK_ONLY_FREE=1`
stops the runner after them.

Judging, all derived from each element's own inputs or exact promises of the rows. Experts: `|y - ref| <= u16 (|ref| + g l1) + g l1` against the
exact double sum (g the K-term f32 chain bound, u16 the bf16 unit), on a global-stride sample of the live rows plus a second sample of sparse rows
(every fourth activation row has at most 16 nonzeros: a dense row's bound under cancellation allows about 2% at K = 5120 and cannot show a 1% coefficient
error, a sparse one's bound is a fraction of a percent); no unwritten rows, dropped slots zero (the dropped slot is the stable identity token 0 / last
slot), three launches identical, and in the decode band (`kMdMaxT`, read from the build's source) of an aligned shape: the same bits for every shared live
row whatever the pass holds, and equal to gemm_nt_ggml's rows. A shape given with `:ref` (the ragged-N smoke) gets the reference bound only. Router: the
device's score error is derived (libr4d's settled exp and log1p, then sqrt: 3u + 2^-37 relative) and propagated through selection and through the
normalisation (score in numerator and denominator); identical-input ties go to the lower expert exactly; NaN is never chosen. Not covered: the plane
layout / relayout / pointer-table path, and ties between different inputs that round to the same f32 rank. Cross-arch comparison against libr4d on the R9700
is a separate leased run. The checker rejects an unknown mode, empty matrices, `top_k > n_expert`, zero budgets, a K that is not a multiple of 256 and an
unopenable hash file, and a run that checked nothing fails.

## W4 decode oracle pilot (RUM19 Slice 1)

`w4-decode-check.cpp` is a standalone CPU checker for synthetic E4M3/W4NL64
inputs. The independent double oracle reads logical canonical codes, while a
float stand-in reads packed bytes. Oracle scale addressing is derived per logical
element independently of the stand-in's stored-row accessor. Exact power-of-two
scale dots cover every output row, three expert entries and both classes in
both projections; pytest compiles preceding-row mutations of each reader and
requires named failures. The toy GU classes are 256×128 and 128×128
(parts 2); down classes are 128×256 and 128×128 (parts 1). These are test
geometries, not production model constants. The arithmetic bound derives from
FP32 operations and BF16 rounding; it is not fitted to output.

```bash
bash tools/lab/radiance/w4-decode-check.sh "$OUT"
# Or run an already built checker:
"$OUT/w4-decode-check" --selftest
"$OUT/w4-decode-check" --fake --tokens 1,4,9 --seed 17
PYTHONPATH=tools python3 -m pytest tools/tests/lab/test_w4_decode_check.py
```

The wrapper masks devices and compiles with C++20 and warnings as errors.
`--selftest` checks decoding, parts/parity, BF16 ties, the bound and all ten
required mutations. `--fake-fault` accepts `nibble`, `sign`, `parity`, `expert`,
`group`, `unit`, `part`, `coefficient` (1%), `unwritten`, and `redzone`;
each must exit 1 with a named failure. Sparse activation rows supplement dense
rows. The live output has adjacent 256-byte canaries on both sides; dropped
rows and class padding must be zero and all owned cells written. Hash replay
checks reproducibility, not numerical correctness. Invalid configurations exit 2.
The pilot accepts even expert counts up to 64, at most 129 tokens and 4096
routed slots per pass.

This proves only the CPU pilot. No plugin, libref, native relayout, row selection,
INT8, device arithmetic, concurrency, full-chain M=129, or performance is tested.
`--rows-only` and `--fixture` explicitly refuse pending later slices.

## W4NL64 host reference (RUM19 H05)

`w4nl64-hostref.cpp` is a standalone scalar host reference and layout adapter for the
W4NL64 (`w4nl64a8h`) packed-fp16 decode form. It reproduces `lane_moe_gemv_w4h2`'s kernel
order (moe-remote/moe_lane_gemm.h:377-458) with file:line: the TK04 exact E4M3→f16
activation staging (all 256 codes, denormal pass-through of codes 1..7, finite ±480 for
0x7F/0xFF), the 16-entry codebook in its exact f16 bits, 16 fdot2 per 32-element group,
the per-64 E4M3 weight scale times 2^-13 and per-128 f32 activation scale fold, the
five-step wave32 shfl_down fold, one bf16 narrow, the GU part/column mapping and the expert
parity/entry selection, plus the no-write refusals (grid past `off[experts]`, `n_base >= N`
or `K % 64`, missing code or scale plane). It is judged against an independent
double-precision oracle that reads the canonical codes (never the stored bytes or the
reference's accessors), with an envelope derived from the counted f32 roundings
(`c = 19*K/32 + 5`, `u32 = 2^-24`, plus one bf16 half-ulp and
a double-precision oracle-rounding allowance) — not fitted to output.
The layout adapter mirrors `moew4_permute` (libr4d/r4d_layout.cpp:1116-1129, inverse at
:1168): the two step swaps, pinned by hand bytes (`40 51 62 73 C8 D9 EA FB` for codes
0..15), an independent element-form store/load, 20k random roundtrips and a wrong-order
non-tautology check; the plane contracts (table value-for-value, second level exactly
2^-13, `[N][K/64]` scale plane stored unchanged) are refused by name. The toy GU classes
are 256×128 and 128×128 (parts 2), down 128×256 and 128×128 (parts 1) and the miniature
roundtrip fixture is 32×128 and 16×128 (parts 2, pitch 16): test geometries, not production
model constants. The default-group plane validator also enforces positive N/K, N divisible
by 16 and K divisible by 128 (r4d_layout.cpp:100-107; r4d_args.h:229,245).
K=64/192 pass the raw kernel K%64 predicate but leave a required activation scale
unstaged (:407 before :447); host execution refuses them. A long-K test crosses
the U=4 lane-reuse boundary. This model establishes only wave32 host behavior.

```bash
bash tools/lab/radiance/w4nl64-hostref.sh "$OUT"
# Or run an already built reference:
"$OUT/w4nl64-hostref" --selftest
"$OUT/w4nl64-hostref" --pipeline --tokens 1,4,9 --seed 17
PYTHONPATH=tools python3 -m pytest tools/tests/lab/test_w4nl64_hostref.py
```

The wrapper masks devices and compiles with C++20 and warnings as errors.
`--selftest` covers the hand values, all 256 E4M3 codes in three cross-checked decoders,
TK04 widening (scalar and packed forms), the codebook in f32 and f16 bits, the layout
adapter, the plane contracts, a two-group hand dot (exact bf16 bits), exact power-of-two
scale dots across rows/entries/classes/groups, the envelope (accepts the model, rejects a
2× error, stays tight on a sparse row), the miniature fixture roundtrip (adapter
agreement, step inverse, unchanged scale plane, canary padding, bit-identical replay,
oracle envelope), the refusals (missing planes, a launched grid row past the routed
count, `K % 64`), the non-finite-reference guard and sixteen named faults on a
denormal-dominated sensitive geometry where each one is guaranteed to bite. `--pipeline`
runs the clean reference on the toy shapes against the oracle with three bit-identical
repeats; `--pipeline-fault NAME` injects one fault and must exit 1 with a named failure
(`nibble`, `sign`, `ftz`, `e4m3nan`, `group`, `ascale`, `unit`, `parity`, `expert`,
`part`, `coef`, `canonical`, `noscale`, `nocodes`, `unwritten`, `redzone`). The live
output has adjacent 128-cell canaries on both sides; dropped slots are zero rows,
unowned class-padding columns are zero and nothing is written past the live view.
pytest compiles source mutants (inverse layout step order, a TK04 bit shift, an
off-by-one weight-scale row, weight-scale group, part column, second level, positive dimensions,
and lane reuse) and requires the named selftest failures. Invalid
configurations exit 2. The one host-unverifiable rounding assumption (each `fdot2` is
one f32 rounding, the AMDGPU V_DOT2 model) is counted in the envelope; the f32/f16
operands are exact, so it is the only per-product rounding. This proves only the CPU
reference. No plugin, no native row, no INT8, no device arithmetic and no performance.

## H08 lane quant + reduce chain oracle (RUM19)

`h08_lane_oracle.h` is a header-only C++17 scalar host reference of the legacy
OutputLane W4 chain (design
`docs/design/radiance-light-harness-ladder.md`, slice H08): the route front end
(count/prefix/scatter/inverse), the gate/up GEMM (`lane_moe_rows_w4_outputlane`, now libr2's,
with mixed per-class N/K and the part_pitch column remap), the gated quant
(bf16-rounded SiLU product, optional 128-wide Hadamard, per-128 absmax scale,
E4M3 codes, the `route_count` early return), the down GEMM over the quantised
plane, the router-weighted token reduce (slot order, one bf16 narrow, dropped
routes contribute nothing, the poison values) and the helper combine
(`combine_row_f16` with the `fabs(v) >= 65520` overflow flag). Every mirrored
rule cites the production source file:line in the header; the packed W4NL64
element layout, the Hadamard butterfly convention and the `v_dot2` association
are pinned where the production code defines them. No HIP, no worker, no
server, no radiance headers.

`h08_lane_oracle_test.cpp` runs it on a miniature case (two tokens, top-k 4,
two parity classes of different widths, an unserved expert that faults the
request, dropped and weighted routes) with 826,207 checks: the conversions
against independent models (double RNE, the compiler `_Float16`, a Sylvester
Hadamard product), each chain stage, and the chain end to end against a double
structural model. Seven independently compiled behavioral mutations (the
Hadamard sign, packed-element pairing, combine threshold, `route_count` early
return, reduce weight, packed-scale row stride and reduction slot order) each
turn a named assertion red. The scale regression uses the production allocation
size and distinct row/chunk scales; a cancellation case pins reduction order.

```bash
bash tools/lab/radiance/h08-lane-oracle.sh "$OUT"
```

The wrapper masks devices and compiles with warnings as errors. This proves
only the host reference: no device execution and no comparison of the real
kernels against the oracle (the H14/H15 card pilots). Disposition:
transitional, deleted with the legacy executor at H5.

## Long-context recall check

`recall.py` (v1, completion style) and `recall2.py` (v2, chat endpoint with reasoning left on) ask a served model for a code buried in a deterministic filler of distinct sentences, at a target prompt size, and score the reply. Question: does the model still retrieve a fact at a given prompt length, on this build and config? It says nothing about general long-context quality, and one request at a time says nothing about several full-length sessions at once.

```sh
# a server is up (see the next section); BASE_URL is its address. Hours at 400K: run it detached.
python3 tools/lab/radiance/recall2.py BASE_URL --out recall.jsonl --gate-sizes 4000,20000 --sizes 100000,250000,400000 --reset-cache
python3 tools/lab/radiance/recall.py  BASE_URL --out recall-v1.jsonl --sizes 100000,250000,400000
python3 tools/lab/radiance/recall2.py --selftest        # offline: prompts, calibration and scoring against an in-process fake server
```

v2 plants three needles (10, 50, 90 % of the prompt, three different sentence forms) and three decoys with near-miss rooms (25, 65, 97 %, the last after every needle), then asks for one needle, or for a room that is not in the text (expected answer `NOT FOUND`). Only the final answer scores (after the reasoning): correct means the asked code is in it and no other code or 8-hex string is; the not-in-text control is correct only when the answer says `NOT FOUND` with no code. The gate sizes (small prompts, four questions each) must all be correct or the run stops with exit 4 before any large size. A resumed run does not trust an old gate record that was scored wrong: that gate request is sent again, and a gate size that does not fit `max_model_len` is a gate failure (exit 4), never a skip. Hex codes in an answer are found in any case, so an uppercase second code scores wrong. Prompt length is calibrated from the server's own `prompt_tokens` and never exceeds `max_model_len - 2000 - max_tokens`; a size that cannot fit is recorded as skipped, never sent.

**Result format.** One JSON object per line, appended and flushed, in `--out`. v2 fields: `size` (target), `depth` (10, 50, 90 or `none`), `rep`, `prompt_tokens` (server count), `ttft` and `wall_s` (seconds), `finish_reason`, `completion_tokens`, `correct`, `codes_in_answer`, `expected`, `final` (the scored answer), `think_chars`, `cached_tokens`, `target_error` (calibrated length against the target, fraction). A server fault writes an error line and exits 2. The file is resumable: finished (size, depth, rep) keys are skipped on a rerun. Exit codes: 0 done, 2 server error, 3 bad arguments or cannot size, 4 gate failed (v2). Keep the JSON lines with the result; an evidence page quotes the counts and the largest `prompt_tokens`.

## Lab serving windows (`lab-window.sh`)

`lab-window.sh` runs one window for a locally served native config: stop the running server, optionally install a release bundle and run Gate E, optionally run one command on the freed cards, then start the config again under an `agent-lease acquire` (default resource `gpu`, TTL 12 h) and wait for `/health`. It is the one script for what ad-hoc window and start scripts did, with these rules:

- every transition (stop, install, Gate E, the command, the start, the health wait) is checked; the first failure ends the window, nothing after it runs, and a failed window says the server was not restarted;
- the previous run directory is never deleted: it is renamed `RUN_DIR.prev-<UTC timestamp>` before the start;
- readiness is tied to THIS start: "restarted" is printed only when the lease holder (PID in `RUN_DIR/lease.pid`) is alive, the new run directory's `session.json` (written by the `bc-serve` started under that holder) has a `running` event, its `engine` PID is alive and descends from the holder, and `/health` answers; the session state must be `running` NOW (a stopping session with an earlier `running` event is not ready), and the engine/session check is repeated after `/health` as the last step before reporting. Another process answering the port, a denied, stale or too-slow lease, or a server that dies never counts. An interrupt (SIGINT/SIGTERM) after the launch command is issued sets a cancel flag the launcher checks before it execs the lease program, stops the holder and its process group once `lease.pid` exists, kills and waits for the launcher, and re-reads `lease.pid`; a start that had only just begun acquiring the lease may still need `agent-lease release` by hand (the TTL bounds it); a health timeout leaves the holder running for inspection;
- a failed install or Gate E leaves production down on purpose (an unqualified candidate is never started automatically);
- Gate E is always the real `gate-e.sh` and must exit 0 AND append a result line ending in `| PASS` to `--gate-e-result`; only the test-only option `--test-gate-e-script` substitutes it, loudly (`GATE E SUBSTITUTED`, also in the steps file); no environment variable can;
- no release path, host path or identity is built in: releases, config, run, work and model roots, and the log directory are arguments; `ROCM_PATH` comes from the environment.

```sh
bash tools/lab/radiance/lab-window.sh --release-root RELEASE_DIR --config engines/radiance/examples/qwen27b-tp3-2x440k.yaml \
     --run-dir RUN_DIR --work-root WORK_ROOT --model-root MODEL_ROOT --log-dir LOG_DIR \
     [--stop-root OLD_RELEASE_DIR] [--install-bundle DIR --install-tag TAG --install-root DIR] [--gate-e TAG --gate-e-result FILE] \
     [--run 'COMMAND'] [--no-restart]
```

`LOG_DIR/steps` has one line per step with its exit code and UTC time. `engines/radiance/examples/qwen27b-tp3-2x440k.yaml` is an EXPERIMENTAL local lab config (2 x 450,560 tokens, static YaRN x4, trained context 262,144); its header states what was and was not verified. It is not a shipped config.

## Legacy W4 measurement adapter (RUM19 H06/H07)

`legacy_lane_bench.hip` is a temporary, measurement-only lab adapter, deleted
with the legacy executor at H5. It compiles the W4H2 GEMV for gate/up and DOWN through
the original `moe_lane_gemm.h` templates. H13a adds one fixed-cell W4H2 gate/up
execution mode with guarded buffers, event batches and raw output. See the
[wire format, source rules, oracle and card checks](legacy_lane_h13a.md). It has
no model loader, Runner, transport or queue. It is not installed,
part of the runtime bundle, or included in a release archive.

Build explicitly with the matched Radiance ABI and ROCm compiler:

```sh
ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 nice -n 15 cmake \
  -S tools/lab/radiance -B <work-root>/builds/legacy-lane-bench -G Ninja \
  -DCMAKE_HIP_COMPILER=<rocm>/lib/llvm/bin/clang++ \
  -DRADIANCE_ABI_INCLUDE=<matched-source>/abi \
  '-DLEGACY_LANE_TARGETS=gfx1100;gfx1030' -DCMAKE_BUILD_TYPE=RelWithDebInfo
ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 nice -n 15 cmake \
  --build <work-root>/builds/legacy-lane-bench --target legacy-lane-bench -j4
```

`--describe` and `--validate-only` both validate and print the host descriptor;
invalid input exits 2 with a named refusal. Supply every geometry parameter
explicitly, taken from a frozen declaration (the following is a synthetic host
test, not captured model geometry):

```sh
ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 <work-root>/builds/legacy-lane-bench/legacy-lane-bench \
  --describe --m 2 --routed-rows 12 --top-k 6 --experts 16 \
  --n0 1280 --n1 1024 --k 2560 --lds-limit 65536
python -m unittest discover -s tools/tests/lab -p test_legacy_lane_bench.py
```

M is token count; this slice requires dense routed capacity M*top_k. N0/N1
include both gate and up; K is shared hidden width. Mixed parity widths use
max(N0,N1)/2 part pitch, output stride max(N0,N1), token activation stride K,
W4NL64 codes K/2 bytes and E4M3 scales K/64 bytes per weight row. Activations
are E4M3 with F32 scales per 128 elements; output is sorted BF16. No defaults
stand in for model geometry. Overflow, negative dimensions, inconsistent token
and routed counts, invalid layout and insufficient declared LDS are refused.
The host LDS budget is hypothetical: it does not prove device eligibility.

The unreachable launch skeleton mirrors `moe_remote_gpu.h:56-80` capability
queries, `:106-108` W4H2 launch, `:914` grid and `:997-1005` gate/up arguments.
It uses shared `required_lds_bytes` and `choose_stage`, actual compiled-kernel
attributes and occupancy, and refuses any fallback. H06 does not validate route
payloads, allocate planes, launch kernels, establish numerical correctness,
measure timing, or prove production dispatch eligibility. Those gates and
replay-sweep anchoring remain later work; the existing worker owns replay.

H07 adds `--projection gate-up|down` (`--kernel w4h2`).
Defaults remain gate-up/W4H2. DOWN requires `--k1`: K/K1 are parity intermediate
widths, N0=N1 is hidden output width. Its activation rows are sorted routes,
stride max(K,K1), and part pitch zero. Gate/up uses a shared K and token rows.
W4H2 reserves LDS
for the larger parity K and uses routes x ceil(maxN/64).

Host budgets refuse with `LdsLimitExceeded`; actual compiled attributes and positive occupancy are
checked only inside the unreachable skeleton. `DownOutputMismatch` refuses unequal DOWN output widths.
The source comments cite the exact production launch ranges. Six explicit
instantiations force both projections and every template through compilation;
there is no execution option. No route payload, device correctness, timing,
production selection, or worker replay fidelity is proved by these checks.

### H10 evidence and offline budgets

`PYTHONPATH=tools python3 -m lab.radiance.kbench_ab run ... --emit-evidence RUN_ID`
(and `probe`/`compare`) writes an opt-in bundle beside the output, under
`evidence/RUN_ID`. Use a fresh run ID/directory per attempt. A bundle is partial
until its final `sha256sums.txt` lands. Each completed cell replaces its JSONL
snapshot atomically; completed bundles are sealed. `run` and `probe` describe
process execution only; they do not qualify correctness or performance.
Comparison evidence records missing, invalid and unverified cells as nonpass.
Its `fixture_provenance_sha256` hashes the report provenance text, not fixture
bytes; the original fixture digest is unavailable from a report alone.

`... kbench_ab evidence RUN_DIR --verify` checks file hashes and record shape;
`... kbench_ab evidence RUN_DIR --compact --out STAGING_DIR` emits a small
receipt and summary outside the source bundle. Inspect before publishing via
the existing `bigcherry.core.paths.evidence_dir` owner. Raw reports and run.json
stay local and may contain environment values or host paths; archive under the
owning run's retention policy, never copy raw captures into Git automatically.
This module is lab-only, not a release qualification or activation API.

`... kbench_ab budget --plan PLAN.json [--probe PROBE.json]
[--history HISTORY.json] [--power POWER.json] --out estimate.json` performs no
hardware access. Plan version 1 has `cells` (`id`, `geometry_class`, optional
`architecture`), distinct physical `cards`, two `arms`, `aa_blocks`, `ab_blocks`
and optional nonnegative `setup_s`, `cooldown_s`, `transfer_s`, `cleanup_s`,
`buffer_s`, `build_cpu_s`. Each cell has two check passes, two windows per AA
block and four per ABBA block. Setup/cooldown are per block; transfer/cleanup/
buffer are run totals; builds are off-card CPU time. Probe has `geometry_class`,
`wall_s` and matching `architecture` when scoped. History maps class to seconds
samples, or architecture to that map. The estimator uses a matching probe then
empirical p90 history. Missing observations yield an incomplete lower subtotal,
not a reservation budget. Power has `watts_low`, `watts_high`, `source`; omitted
power is unknown. Watts are per board, not aggregate host power.

Only serial shared-card L0–L3 schedules are supported: all listed cards are held
for the whole window. L0 permits no cards and reports zero card time. Parallel
schedules and L4 load/restore lifecycle forecasts are refused. This H10 scope
does not implement the design's full L4 cost model, convergence/provenance
schema, raw archive retrieval, or forecast/actual reconciliation.

### H01–H03 offline receipts

The versioned `sides`, `cells`, `receipt`, `aa` and `abba` commands are offline
validation tools. `run`/`probe` retain the v1 execution manifest; the v2 side
resolver is not a device executor. V1 parsing/comparison is retained. Resume
now binds selected libraries, fixture bytes and each fresh attempt receipt;
old or mismatched manifests are refused. Attempts preserve failed outputs.

`aa` and `abba` require `--scope scope.json` in addition to the registered side
artifact digest and device index. Scope contains exactly `fixture_sha256`,
`device_bdf` (canonical PCI BDF), `cache_policy`, `thermal_policy`, `power_policy`
(safe identifiers for the owner's registered policies), and `required_cases`
(the nonempty list of full parsed case keys: op, kernel_family, geometry,
step_key, step, operands). Both commands require the full registered case set;
changing fixture content, cache, thermal or power policy invalidates reuse.
These are caller declarations, not measured hardware receipts: the caller must
supply evidence for the declared regime. The within-pair trend test does not
prove freedom from common-mode drift.

`kbench_statistics.py` owns the pure block statistics, exercised by the harness
host tests. Confidence denotes one-sided coverage; AA uses a supported binomial
order-statistic rank and AB bootstraps whole blocks. The familywise correction
and resolution ceiling are registered before comparison. Unchecked or capped
cases cannot qualify a candidate. No device or performance qualification is
established by these offline commands.

For reusable `run`/`probe` receipts, pass `--case-plan plan.json`, mapping side
labels `a`/`b` to op names to nonempty lists of full parsed case keys (the same
key shape as `required_cases`). The plan is part of the effective configuration;
partial attempts fail and resume requires the complete registered list. A v1
run without a plan can still execute, but its outputs are never reused. This is
an intentional fail-closed resume change; the report formats are unchanged.
Native v2 sides must declare ABI, SDK, compiler, toolchain and source digest;
these are provenance declarations, not a host inference of device compatibility.

Logical cells require a common `operand_shape` reference alongside token/expert
geometry. It is included in cell identity; changing implementation names alone
does not change identity. Concrete uniqueness also covers each side's physical
shape, strides, activation contract and layout transform. Build-id sides declare
ordered `libraries` and ABI/SDK/compiler/source/toolchain provenance just like
native library sides, and validate their build receipt through the existing
build owner before hashing the selected library bytes.

Every concrete cell side must declare `operand_shape`, `strides` and
`activation_contract`. A same-format physical shape must match the common
logical shape; missing declarations and incompatible operands are refused.

### Cross-provider `aa`/`abba` (validated cell mapping)

`aa --cells CELLS.json` and `abba --cells CELLS.json --b-side DIGEST` join
two providers' report declarations for one logical cell. **Measurement admission
is unavailable**: AA records `measurement_admission: unverified`; ABBA emits
`unverified` / `inconclusive` even for rows labelled `ok`. Exit 0 is a completed
offline analysis, not an admitted comparison. The join is the
validated mapping, never report-name normalisation: each cell side optionally
declares `row`, the EXACT physical case key its provider's report emits
(`op`, `kernel_family`, `geometry`, `step_key`, `step`, `operands` — the same
shape as `required_cases` keys). In cell mode a row is mandatory on every cell
side and is checked for consistency with the side declaration
(`row-op-mismatch`, `row-kernel-mismatch`, `row-dtype-mismatch`, parser-size-key
violations, `duplicate-row` when one row serves two cells). Each provider's
block reports must carry exactly the declared rows: an undeclared reported row
is `unmatched-row` and an absent declared row is `missing-row` — both refuse by
name. The providers' different row/dtype keys are preserved in the output
(`a_binding`/`b_binding` per case: physical row, declared dtype, physical
shape and named `layout_transform`); the original reports are read, never
edited.

Declared artifact identities are recorded as v2 digests: `--side` (A provider)
and `--b-side` (B provider, required with `--cells`). These caller-supplied
values do not attest which binary ran. Identical digests are
`identical-artifacts`; the same physical row declared for both providers is
`cross-provider-row`. The mapping file is frozen into the AA receipt by
`cells_sha256` plus the per-cell A-side binding; `abba` re-checks both, so a
transform or row edit after the AA freeze is refused
(`calibration-mapping-differs`, `calibration-binding-differs`), and a
calibration from the other join mode is refused (`calibration-mode-mismatch`).
In cell mode `scope.json` `required_cases` holds the registered LOGICAL case
descriptors (the cell's semantic identity plus its recomputed `cell_id`), not
physical row keys; A and B reports must still name the same recorded fixture.
Unchecked data keeps the H03 contract: a bound row not `ok` in every report of
a side makes that cell `unverified` (named) and the run `inconclusive`, never a
speed verdict. Logical-cell rows labelled `ok` also remain unverified with
`missing-measurement-identity`: declarations cannot establish executed artifact,
common fixture, conversions or checked/timed input identity.
Exact-key `aa`/`abba` (no `--cells`) is unchanged. Host tests:
`KbenchABCrossProviderTests` in `tools/tests/lab/test_kbench_ab.py`.

The existing H13a owner emits schema1 launch JSON plus separate oracle JSON,
not native Speed/Correctness Markdown. Passing either as an analyzer report
refuses with `unsupported-measurement-format`. Its row-only event batches lack
the native precision-stop `n`/`ci` fields and BF16 conversion timing. Neither a
passing all-element oracle nor the hypothetical INT8 reference supplies a native
execution receipt. No adapter can faithfully fill those gaps by computing a CI
from six event batches or renaming rows. Native RKB v6 also lacks the common
exact-byte import/full-output bridge documented in `docs/evidence/KAB04/`.

The remaining interface belongs in these existing measurement owners: receipts
must bind the actual binary/libraries/source/ABI, canonical fixture/BF16/routes,
both conversion planes and physical layout roundtrip, full matching-dtype oracle
output/guards, checked-versus-timed input equality and measured full-chain timer
samples/convergence to each exact side row and process/block. Preserve raw bytes
and cryptographic digests, BDF and registered cache/thermal/power scope. A native
fixture provenance line is text identity, not the scope's fixture byte digest.
Only after both owners supply that evidence can a validated reader admit it;
there is no CLI override or synthetic receipt promotion path. The mapping,
coverage checks, calibration freeze and refusal changes are independently
publishable offline preparation; actual cross-provider measurement is blocked.

### H11 shared energy adapter (RUM19)

`kbench_power.py` consumes existing `unit_stress.read_telemetry` records;
that collector reuses the approved hardware snapshot and sensor readers.
It adds no sampler or power writes. `telemetry_energy` checks stable controls
and device identity, sensor status and units. `record_energy(run, raw_path,
rows, start_ns, end_ns, completed_calls=..., scope=...)` feeds H10
`EvidenceRun.add_raw` and `add_progress`, recording gross board J/op and the
original collector artifact. The caller provides synchronized completed batch
boundaries and completed calls; net idle-subtracted J/op remains absent.

Power integration interpolates edges and refuses missing reads or gaps above
twice the local lower-median cadence (one missed poll budget). Single-interval
windows need surrounding cadence evidence. Counter increments require explicit
`counter_continuity_validated=True`: the acquisition must establish no reset
and less than one modulus per adjacent read; the current collector exposes
power, not a validated energy counter, so normal use falls back to power.
Counter edge interpolation is estimated, exact-edge deltas measured.
`align_clock` uses two covering synchronization anchors to correct linear
clock offset/rate drift. Without anchors timestamps must share the boundary
monotonic clock; nonlinear drift and acquisition uncertainty are unverified.
Sensor support, overhead and A/A energy repeatability require a leased card.
Host tests: `tools/tests/lab/test_kbench_power.py`. Disposition: transitional
RUM19 lab adapter, retire into the existing evidence owner after qualification.
