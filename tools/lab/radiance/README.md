# Radiance lab operations

Before adding a probe, check the [feature catalogue and diagnostics workflow](../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run).
Reuse paired native tuning receipts for configuration and recorder providers for counters.

Start with the [Radiance runbook](../../../docs/reference/engines/radiance/RUNBOOK.md) for production/lab source composition, native serving, layouts, and admission/refusal contracts. The lab source is **production plus evaluated fixes and explicit experiments**; the validated remote-MoE hand-off is already in production. Build without a hand-off experiment:

```sh
PYTHONPATH=tools python3 -m bigcherry build --lane radiance:stock:linux-radiance
```

`lab-build.sh` provides `rad_build LOG` to sourced lab scripts. It reuses builds only for matching recorded engine/config trees and ROCm SDK, requiring both the engine and helper binaries. For development serving from this build, use native `bc-serve serve CONFIG --configs DIR --engine-binary BUILD/bin/radiance --model-root ROOT --run-dir RUN`.

## Gate E: a release's install, start, canary and stop

```sh
# Waits for the release's three assets, installs into a fresh root, verifies, starts flashnext-4gpu, qwen27b-tp3-long-q8 and
# qwen4-tp2-xtx-iq8r, Glimmer and NemoChonk. Each short lease covers the canary, load and restore check. Prints one
# result line. --discard deletes its temp files after a pass; --from DIR tests locally packed assets.
# The layouts and heat files are those of this checkout's layouts/radiance (a release carries none), so run it from main.
bash tools/lab/radiance/gate-e.sh bc-radiance-2020.11.2 --wait --result gate-e-result.txt
```

After the timed start stops, Gate E runs a separate stock-power arm with 16,384 cache tokens and 4,096 MiB of host KV. It asks for a word, fills more than one device pool with other prompts and repeats the first prompt. The return must answer correctly, reuse at least half the prompt and increase the fresh RAM restore count without blocking reclamation. Check the restore folder's load files for a failure. The production measurements and the capped arm have separate plan stores.

The mixed load reserves one slot for the long prompt and starts it after up to four short replies produce output. Check `mixed_active` before comparing runs. It counts replies that produced output on both sides of the arrival. `mixed_p95_ms` and `mixed_worst_ms` describe output gaps overlapping the long prefill. `mixed_pause_s` covers the entire short replies. Treat older samples separately because they released the long prompt after the first reply started.

The line has the Gate E evidence table's columns (release, archive id, flashnext start seconds, qwen27b-tp3-long-q8 start seconds, PASS or FAIL with reasons; rates, load test lines and the Qwen4 start time follow in parentheses; `layouts` names the commit of the layouts it started). See `gate-e.sh` for the checks.

A layout change reaches hosts without a release, so CI reads every layout with the latest published release
(`tools/bigcherry/release/layout_check.py`, no card and no model file), and reads the production layouts with each packed
bundle. It finds an option or key the release does not know, not a wrong budget or kernel choice. A test layout that needs
a newer release states `x-bigcherry.min-release`; a production layout may not.

### Recording feature activity

Gate E currently retains a result line. For automated collection, save the engine's
`/metrics` response as `metrics.prom` beside the engine log after load and before
stop. Once the layout passes, use the exact config served and its run directory.
Run the import in a documentation worktree, once per successful start.

```sh
python -m bigcherry feature-report "$config" --run "$run_dir" --record "$release_tag"
python -m bigcherry feature-report --page
```

The importer uses counters and helper logs. Skip failed or skipped starts. Keep
the compact evidence summary with the Gate E record, link it in the proof's
`evidence` field and regenerate the page. Preserve existing comparisons when
refreshing a release. A positive counter establishes activity. Add a
`measurement` only for the specific quantity tested. In particular, concurrent
progress during a prompt does not identify a scheduler policy, and a successful
multi-card run does not identify the selected exchange kernel.

## Comparison gate before publishing

```sh
python3 tools/lab/radiance/comparison_gate.py --old "$OLD" --new "$NEW" --out "$OUT" --dry-run
python3 tools/lab/radiance/comparison_gate.py --old "$OLD" --new "$NEW" --out "$OUT"
```

Set `BC_MODEL_ROOT` and `BC_WORK_ROOT` or pass `--model-root` and `--work-root`. Both build roots contain `bin/radiance` and `radiance_home/bin/bc-serve`. Use a task worktree and a private output directory. The preview reads binaries and weights, checks layout compatibility offline and estimates card time. `--checks quality,switch` runs only those checks, for the work that needs no quiet host: nothing is stored, the run ends `INCOMPLETE`, and a later run with the same arguments and `--out` (without `--checks`) does the rest. `--accept` can be added on that later run without measuring again.

The live command plans first, hashing the model files without a card (the hashes are kept in the work root, so a preview warms them), then takes one GPU lease. The ROCm SDK whose objdump and version the gate reads is `sdk` in `comparison_gate.toml`. Repeat with the same arguments and output directory to resume completed checks. Keep the table and JSON from that directory and commit the updated `comparison_gate.jsonl` in the release PR. Leave raw logs in scratch.

For the full RAM save check, add `--full-switch` alone to the comparison command. The gate first learns Flash-Next's helper mailbox size, fills the production 27B cache beyond the shared-memory folder budget, switches to Flash-Next and returns to the three most recent conversations. The check requires a partial save with mailbox room protected. Each returning prompt must retrieve tokens from RAM and give the new answer. The log records how many tokens fit, file bytes and stop and reload times. The test uses a private RAM folder without disk overflow.

The default selection uses the runtime files, layout kernel lists and device code. An engine or serving change runs speed, cold first token and long context on every production layout. The switch uses the 27B, Flash-Next and the 27B again. Use `--format-changed` for arithmetic changes inside the engine's weight or cache formats. Use `--all` or `--layouts NAME,NAME` to force all applicable checks. Configure references under `references/kld/NAME/reference` in the work root. Quality uses the two-card topology for Flash-Next and a second batch size for NemoChonk when a reference is present.

Gate E's fixed load supplies four step times and the mixed first-token time. On the 27B, a draft loss requires both tokens per second and tokens per step to fall for the same sample. The gate compares each figure with the worst of the last five comparable passes. The old build is also measured only where there are fewer than three records and none of its own, under its digest or its release name; with fewer than three, a reading counts as outside only beyond 1 %. A suspected loss triggers old/new and new/old pairs for that check. It stands only if every new reading, the first included, is worse than every old reading of the session, and still does after a third pair. A sustained shift between the first and last three results triggers confirmation against the oldest compatible installed release alongside the old build. Quality has no pairs, since the score repeats: the old build is scored once if it has no record, and the new score fails above the limits of `comparison_gate.toml` (`[quality-limits]`: mean, p99 and first-choice agreement). The model switch is judged on correctness only; its stop and reload times are recorded. A confirmed loss or missing reference needs explicit lead or owner approval with `--accept LAYOUT/CHECK=PLAN-ID`. A fault or incorrect answer always fails.

Gate E stages rows under `GATE_E_STATE` (default `$BC_WORK_ROOT/gate-e-state`). The next comparison imports them when it verifies the weights. A drop over 10% in either single-client step time or eight-client throughput adds a CHECK SPEED warning without changing Gate E's verdict. The short decode sample has no vote.

The initial load rows come from [Gate E](../../../docs/evidence/2026-11-24-gate-e-runs/README.md), using the recorded layout revisions or release tags, release dates and the release host's model and platform fingerprints at import. Those older logs lack independent file hashes. Historical [Flash-Next](../../../docs/evidence/2026-11-24-flashnext-config-comparison/README.md) and [27B](../../../docs/evidence/2026-11-30-rel02-2.4.1-regression/README.md) quality scores have separate keys because their settings differ. Add a layout digest equivalence to `comparison_gate.toml` only with a reason and a PR proving equal kernel selection. Register each new load digest. Change the load version for new prompts, token counts or measurement semantics, the cache format for incompatible cache changes, and the measurement version for other workload changes. The filler text of the long-context probe is the docs tree and is not part of the key.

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

## Where a decode step goes: step-split.sh

`step-split.sh BUILD LAYOUT.yaml OUT` starts one layout (a shipped config or a variant) as a lab run with the helpers'
lane trace, drives one decode stream and prints the engine's step time and the split between the engine's wait and each
helper's own time. Instrumented and at stock power: for finding where time goes, never for performance figures. Run it
under the lease of the cards the layout uses.

## Launch and quality

The retired shell launch path is not an entrypoint. Hold the exclusive GPU lease for the **entire** native session, including measurement and verified shutdown. Start a named production configuration from an installed and verified release; for a local developer build supply all required native inputs explicitly:

```sh
BUILD=/absolute/completed/build
"$BUILD/radiance_home/bin/bc-serve" serve qwen27b-tp3-long-q8 \
  --configs layouts/radiance/production \
  --engine-binary "$BUILD/bin/radiance" \
  --model-root /absolute/MODELS \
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
KSR05 rather than creating another qualification authority.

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
KSR05 and release-gate owners alone promote or retire implementations.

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

## W4 row GEMV scheduling (RUM51)

`gemv-rows-bench.hip` compares the pre-RUM51 kernel (`previous`, frozen
from `02a2d5c60` in the bench) with the production selector. The selected
kernel stages activations while the first wave finds the expert weights.
One barrier publishes both. The number of rounds is
`ceil((K / 32) / wave_size)`. Equal class shapes with whole activation
groups that fit one prefetch batch use this schedule. Other admitted shapes
use the general kernel. The card's measured M bands still decide when a
plugin runs GEMV. This bench measures GEMV directly, including outside those bands.

Both arms use the live-first grid and identical seeded W4NL64 operands.
Gate/up (N=1280, K=2560) and down (N=2560, K=640) run at 1, 4 and 8 live
tokens, capacity 8, top-k 10 and 256 experts. The bench alternates the arm
order over five batches of 400 calls after 100 warmups. Each cell reports
median device microseconds per GEMV, live and full FNV-1a hashes, and
`production/previous` (lower is faster). Expect six `equal to previous`
lines per device. A byte or hash mismatch, unwritten live cell or nonzero
tail fails the run. Timing regressions require separate review.

Build from the repository root with `BUILD` set to a scratch directory
under the work root. Run the binary under a lease for one matching card.
This synthetic screen changes no serving or power settings. RUM51 also
requires an engine A/B before acceptance.

```bash
hipcc -O3 -std=c++17 -ffp-contract=off \
  --offload-arch=gfx1030 --offload-arch=gfx1100 --offload-arch=gfx1201 \
  tools/lab/radiance/gemv-rows-bench.hip -o "$BUILD/gemv-rows-bench"
"$BUILD/gemv-rows-bench" gfx1100
```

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
W4NL64 (`w4nl64a8h`) packed-fp16 decode form. It reproduces the kernel order of the
Gemv kernel (kernel-shared/w4/moe_w4_gemv_rows.h, the former helper-private `lane_moe_gemv_w4h2`) with file:line: the TK04 exact E4M3→f16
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


## Nano qualification

NCK04, NCK07, NCK08 and NCK11 use the [Radiance extension guide](../../../docs/guides/RADIANCE_EXTENSIONS.md).
The lab drivers require Python, PyYAML, a matched experimental engine, its native
owner and the IQ8R-head Nano container. Keep one whole-machine GPU lease around
each live run and reserve an unused output path. No candidate is installed.
Use the maintained trial driver to launch and stop the owner. Keep the log and
config receipts with the run. These scripts stay in the lab until qualification.

For an already running, otherwise idle leased Nano owner, the following sends
four distinct 32K windows with 1536 generated tokens inside each window.

```bash
python3 tools/lab/radiance/nck11_load.py --port "$PORT" --out "$RUN/four.jsonl" \
  --sizes 32768 32768 32768 32768 --output 1536 --seed 10
```

Use disjoint seeds across rounds on a reused owner. Sampled running and
waiting counts, active prefill, decode overlap, VRAM peaks, cache usage and
counter deltas accompany the final responses' token counts and timings.
Inter-token percentiles are histogram bucket upper bounds. Wall rate includes
cold prompt processing. A client can finish before another starts decoding.
Such a run cannot verify the requested simultaneous sessions. A rejected run
exits nonzero and retains its trace. This synthetic load exercises capacity.
Use the separate retrieval and quality probes to check answers.

## Nano first divergence and pipelined prefill

NCK13 and NCK14 own these temporary diagnostics. Keep them out of installed
architectures. Use a trusted Ninja build with the Nano patches, matching
patched source, native dependencies, PyYAML, NumPy, ROCm and rocprofv3.
Set absolute paths for `BUILD`, `SOURCE`, `MODEL_ROOT`, `CORPUS` and a
fresh `RUN` under the lab artifact root. Set `RANKS` to the three PCI
addresses in XTX, XTX, R9700 order. Leave helper and draft execution off.
Allow space for three full reference distributions and private traces.

```bash
export BUILD RUN
lab=tools/lab/radiance
mkdir "$RUN"
python3 "$lab/nck_trace_configs.py" --model-root "$MODEL_ROOT" --ranks "$RANKS" \
  --corpus "$CORPUS" --out "$RUN/jobs" --chunk 2048 --minimum 256
python3 "$lab/nck13_capture.py" "$SOURCE" "$RUN/trace"
python3 "$lab/nck_private_plugin.py" "$BUILD" "$SOURCE" "$RUN/trace"
bash "$lab/nck_trace_run.sh" trace
bash "$lab/nck_trace_run.sh" force
for arm in pair three forcedpair forcedthree; do
  python3 "$lab/nck13_compare.py" "$RUN/jobs/reference" "$RUN/jobs/$arm" >"$RUN/$arm.json"
done
# Choose one experiment per fresh RUN. Repeat the serial controls for each.
mode=gdp
python3 "$lab/nck14_stage.py" "$SOURCE" "$RUN/$mode" "$mode"
python3 "$lab/nck_private_plugin.py" "$BUILD" "$SOURCE" "$RUN/$mode"
bash "$lab/nck_trace_run.sh" "$mode"
for trace in "$RUN"/jobs/*-timeline/*kernel_trace.csv; do
  python3 "$lab/nck14_overlap.py" "$trace"
done
```

The runner takes an exclusive GPU lease per invocation. It checks for
occupied memory before each native KL process. Use only trusted, matching
trace directories. Keep raw tensors private. Synchronous reads and the
forced-route intervention invalidate performance comparisons. The latter
replaces both IDs and weights on 32 causal rows, so interpret only those
rows. The GDP replay masks whole scale groups on TP1. It retains the full
GEMM shape and may use a different kernel from a physical shard.

The `gdp` experiment splits the output projection and reduction after the
recurrent update. Both pieces must fit the observed wide GEMM and two-shot
reduction bands. The `shared` experiment overlaps shared compute with the
latent reduction and routed finish on eligible single-pass MoE steps.
Neither changes KV positions. Both keep collectives on lane zero. Decode,
mixed steps, drafts and implicit pipeline selection stay serial. Turn
`pipelined-prefill` off for the matched control. Unset `RADIANCE_HOME`
to restore normal plugin discovery. Compare pipe against self, then tp1
against the independent control. Cross-queue dispatch overlap includes
stalls. Require separate wall runs before claiming any speedup. Retire the
private variants when the measured winner has a qualified patch or when
the overlap experiments are closed.

### Nano drafting and quality

Use the [Nano profile](../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml) with a fresh leased server per arm. For the control set `num-speculative-tokens` to zero and remove `draft-window`, `draft-verify`, `draft-hybrid` and `draft-coupling`. After the canary, run `python3 tools/lab/radiance/nck18_mtp.py PORT` with no other clients. Keep the JSONL and shutdown log. Check the token pool and all rank mover summaries. Use `--streams 1 4 8` only after allocating eight slots. For adaptive speculation inspect `verify_depth_counts` and `mean_verify_depth` per cell. An empty histogram means no reported verification depths. The hybrid counters alone cannot establish that the window changed. The six real Gate E prompts run once solo and twice across three waves of four. Wall rates include prompt time. Decode milliseconds use decode-only steps. Tokens per step exclude the initial token of each response and include mixed steps in the denominator.

To isolate hybrid lookup while retaining MTP, set `draft-hybrid` to `"on"` or `"off"` on otherwise identical models. Repeat three times per mode. Report the median for each temperature and stream count. For an eight-client stress run use eight 131072-token slots and `--streams 8`. Check residency separately because the cache allocation and scheduler differ from the four-slot profile.

For the cold 34K screen use `python3 tools/lab/radiance/nck04_depth.py --port PORT --size 34816 --seed 4732 --out cold.json`. The 512-token reservation leaves 34304 input tokens. For a budget diagnostic, restart the owner and add `--max-tokens 2048` with a fresh output path. Verify equal input hashes and zero cached tokens. Keep both results. A length finish fails even when all three numbers appear during reasoning. The exact offsets can interrupt a distractor record. For a separate diagnostic add `--whole-records`. This replaces only clipped distractors with line breaks. Check that fact positions and prompt length match the original. Expect a different input hash and retain the original score. Use `--size 250512 --seed 7193` for the 250000-token check under a separate output name.

Generate the corpus from a checkout with the revision pinned in the script. Follow the [recording procedure](../../../docs/evidence/2026-12-22-nemochonk/README.md#paired-quality-against-native-bf16) between these two commands. Check model digests and rank logs separately.

```bash
python3 tools/lab/radiance/nck13_corpus.py > corpus.jsonl
python3 tools/lab/radiance/nck13_paired.py native a --baseline tp1 --gate
```

The gate fails if the mean KL change is strictly positive throughout the interval or the top-1 change is strictly negative throughout its interval.

### NCK24 grouped MXFP4 projection

NCK24 owns `nck24_gate.cpp`. It compares the public fused expert projection row from two trusted gfx1100 plugin builds. Keep the probe with the prefill investigation until native replay covers both strided and device-pointer tables and checks live sorted rows separately from unused output. It loads the supplied shared libraries, allocates synthetic tensors in VRAM and prints the median of 11 timed launches after two warm-ups. A missing row, launch error or changed live byte or scale fails the comparison. Inspect the times separately. No weights, configurations or installed libraries are written.

Compile under the build lease with the matching ROCm SDK and Radiance ABI headers. Use a fresh output directory. Inside a GPU lease exposing only the XTX being tested, run each layout against the two built libraries. `OLD` and `NEW` are absolute paths to `libr3d-bc.so`.

```sh
g++ -std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -I"$HEADERS" -I"$ROCM_PATH/include" \
  tools/lab/radiance/nck24_gate.cpp -L"$ROCM_PATH/lib" -lamdhip64 -ldl -o "$OUT/gate"
"$OUT/gate" "$OLD" "$NEW" strided
"$OUT/gate" "$OLD" "$NEW" pointer
```

For NCK26 short steps, append a route-list filename to either gate command.
Use [the extended replay](../../../docs/evidence/2026-12-23-nck26-up/replay.txt),
[the six replay batches](../../../docs/evidence/2026-12-23-nck26-up/routes.txt)
or one line per batch with a token count (1–64) followed by ten integer expert
IDs per token. IDs are global, from 0 through 511. The first XTX owns IDs
0 through 163. This mode checks all codes and scales including the inactive
tail and times 101 launches after ten warm-ups. It replays expert assignments
with synthetic weights and activations. The default prefill mode is unchanged.

After the recorded batches the probe generates eleven seeded batch sizes and
one stress case with an offset of 17, sentinel IDs and extreme scale codes.
For cold weights, use the HIP compiler under the build lease. The probe then
touches 192 MiB before each recorded and generated launch, outside the timed
interval. The host-only compiler above leaves the weights warm.

```sh
"$ROCM_PATH/bin/hipcc" --offload-arch=gfx1100 -std=c++17 -O2 -I"$HEADERS" \
  tools/lab/radiance/nck24_gate.cpp -ldl -o "$OUT/gatecold"
# Run inside the XTX lease.
for layout in pointer strided; do
  "$OUT/gatecold" "$OLD" "$NEW" "$layout" docs/evidence/2026-12-23-nck26-up/routes.txt
done
```

The 65-token control stays below the wide dispatch threshold. At 66 tokens ten routes per token cross the four-routes-per-expert threshold for 164 experts. Other adjacent sizes cross the tile changes at 8, 24 and 64 routes per expert. The pointer case spans a broader exponent range so that adjacent columns need different scale handling.

## Compare time between exchanges

For a multi-rank rocprofv3 kernel CSV, use the exact agent IDs from the trace.

```sh
python3 tools/lab/radiance/kernel_trace_summary.py "$TRACE" \
  --exchange '_ar_|allreduce' --match dot_decode \
  --rank 'Agent 1' --rank 'Agent 2' > dispatch.csv
```

This mode matches the same ordered collective symbols across all agents. It
requires a complete trace with one common sequence of exchanges. Optional
`--start-ns` and `--end-ns` select complete intervals on the lexically first
agent in the trace clock. Overlapping dispatches on each agent share a time
line. The earliest completing active dispatch gets each busy interval once.
CSV includes collective durations in each agent's busy share. The estimate on
stderr excludes exchange costs and idle gaps. It halves matching kernel times
on selected agents, then picks the slowest agent again for each interval.
Use this estimate to prioritize experiments. Measure actual throughput
without profiling before accepting a change.
