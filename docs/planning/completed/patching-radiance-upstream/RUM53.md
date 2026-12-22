---
id: RUM53
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-17T21:09:19.305561+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Master plan: bump Radiance 2.9.0 to v2.10.1 (ABI 51)

## Description

Move the pin from 2.9.0 (acd90986) to v2.10.1: two upstream commits, 538 files, plugin ABI 50 to 51. Triage verdict: patches-affected (64 of 66 managed patches anchored in changed files; two drift failures in the libr3d-bc native rewrite of r4d_moe; upstream removed the MoE block option sh_router_rows). Gains for our rows are unknown: upstream notes name none; the engine-relevant changes are the MoE block (cyclic TP6, gated int8 expert rows, sparse6 W4A8), r4d_moe.hip (+1300 lines), int8 GEMM, hc_bf16 and qsa-pair attention. Most of the diff is other model families and other GPU families. Order: land N4 and delete the private lane first (fewer helper kernels to carry), then bump; RUM52 (cluster merges, anchor-repair suggestions) runs ahead of or alongside.

## Steps

0. Baseline. Land N4 and delete the private helper lane (its exclusive kernels, selection paths, tests); finish the rad0111 disposition. Record the installed comparison release. N4 ship gate: speed level with main (met: 21.2-21.3 ms/step both) and KLD/top-1 against a reference recorded from main, with main's own helper layout as the noise floor; the helper top-k combine (engine gather mul+add vs private fmaf) is a one-rounding difference, not a defect; no arithmetic compatibility mode.
1. Decide what survives. Resolve v2.10.1; run pin-triage (verified-repair pass, PR 3163) with JSON; reconcile every registered patch and owned-origin (r4d_gemm_iqr, r4d_8a8_host_helpers) against upstream: retain, repair, consolidate, move to an owned extension, or superseded (archive whole and unchanged, record successor and evidence). rad0101 (whole-expert split) is a supersession candidate: upstream now derives whole-expert ownership, compare then archive or repair.
2. Declare and port, in an isolated bump worktree, through the pin-bump orchestrator (it writes the pin, built-against and release-line metadata; no manual identity edits). Apply verified repairs; resolve the 10 manual items in dependency order: r4d_moe.hip.rw block 4 (move gfx11 r3_form to a separate kernel argument, keep upstream cyclic6 mode bits 4-6 untouched, update every launcher/declaration/consumer, remove old packing; no other spare-bit range); rad0032 before rad0033 (dependent); rad0048 and its test assert ABI 50 (reconcile to ABI 51 only after checking the KV contract; no ABI 50 compatibility); rad0051 prefill/decode as one KV kernel package (typed hook, not a 750+ line regex; do not raise the guard limit); rad0081 (reattach verification at the new allocation boundary); rad0017, rad0018 (reattach at the lifecycle/ownership declaration boundary). Review changed owned origins; do not just advance origins.toml.
3. Contract. Consolidate surviving clusters (MoE handoff rad0002/0004, TP and pipelined prefill rad0016-0027, three-rank collective rad0032/0033, route replay rad0044, KV ABI rad0048-0054, tier rad0076-0086) with composed-source equality before and after; fewer attachments, not larger regexes. Fold affected RUM26 (N4 deletion), RUM32 (override-library reconciliation against pristine v2.10.1 native libraries; drop redundant overrides), RUM42 (separate form argument, allocation extent, attention instantiation, r3_ helper names) and RUM23 (KV encoding audit against ABI 51) slices into this work; delete each rewrite or helper whose replacement is qualified.
4. Card-free gates: every recipe source and the catalogue-wide patch-rebase-check (radiance-native, radiance, radiance-diag, radiance-routing-evidence, radiance-vtp44-evidence, --all; recipes are the authority); pin-bump resume through drift, owned-origin check, composition-anchor and syntax, components-build, component-plugin-abi (existing layout check stays), component-tests, lane build, CPU smoke; model-roster preflight (retired encodings, IQ8R scale grouping, rank-local shapes, KV formats, kernel selection) before any card.
5. Final kernel roster by unit harness (no per-patch serving A/B): grouped MoE W4/I8 (form, live-row geometry, resources), native helper block on captured routes, IQ8R/IQR rows, B16 attention, three-rank collectives, owned-vs-native rows on gfx1030/gfx1100/gfx1201 where supported. Drop redundant overrides before the integrated run.
6. One integrated candidate against the installed comparison release: Flash-Next 4-GPU, 27B TP3, Qwen4 whole-expert layout if rad0101 changes, affected packed-KV configs; decode and prefill reported separately; pin-bump --accept PASS and the release record (releases/v2.10.1.json) present on the bump branch before merge.
7. Release: merge, pin-release, install, Gate E, evidence row. Close RUM23, RUM50 (after release-time state-path cleanup), RUM52; record the measured bump cost (hours, manual repairs, patches and rewrite blocks removed) in RUM52. Keep separate: RUM14, RUM22, RUM31 (needs inspection), RUM36, RUM51.
Owners: lead (scope, baseline, card windows, acceptance); bigcherry-2 (MoE argument contract, override libraries, attention, kernel measurements); 27B workers (rad0016-0033 / rad0048-0054 / rad0076-0086 / rad0002,0004,0044,0101 packages, one integration owner per overlapping core file); Codex (integration, tests, composition equality, orchestrator run, independent review). Estimate 16-35 engineering hours, two to three working days elapsed.

## Detailed Solution & Technical Design



## Code Samples & Guidance

### A. Archive procedure (one PR in RUM53 step 1; the same steps for each of rad0023, rad0042, rad0090)

```sh
W=<bump worktree>
cd $W
git mv engines/radiance/patches/rad0023_ar_timeline engines/radiance/patches/archive/rad0023_ar_timeline
mkdir -p engines/radiance/patches/archive/rad0023_ar_timeline/tests
git mv tools/tests/patch/test_vtp31_ar_timeline.py engines/radiance/patches/archive/rad0023_ar_timeline/tests/
# precedent: rad0005, rad0039 moved their package tests the same way
# package files stay byte-identical: no edits inside the moved directory
```

recipes.toml:
```toml
# delete [patch-set.ar-timeline]; [source.radiance-diag] patch-sets = ["serving-core", "moe-remote-diag", "step-phase-trace"]
#   and its description loses "one-shot collective timeline (rad0023)"
# delete [patch-set.rad0042-diagnostic]; [source.radiance-vtp44-evidence] patch-sets = ["serving-core", "rad0043-diagnostic", "route-record-replay-diagnostic"]
#   description loses "KV selftest cases"
# [experiment.tier-offload] patches = ["rad0084_step_time_histogram", "rad0085_recorder", "rad0086_tier_tail_attribution"]; description loses rad0090
```

Other edits:
```text
rad0023: patches/naming-exceptions.toml: delete the 4 layer = "patch:rad0023_ar_timeline" entries
         tools/lab/radiance/ar-timeline.py: delete (it reads only rad0023's files); TOOL_DISPOSITION.md: delete its row
         docs/planning/active/run-dense-27b-virtual-tp/VTP36.md step 2: --profile-ops; rad0023 archived (restore = new patch identity)
rad0042: engines/radiance/model_constant_guard.toml: delete the [[allow]] and [[name_allow]] entries whose path is rad0042's patch.py
rad0090: components/serving: delete authored_step_probe() and the {"step_probe", ...} report field (native_fleet_config.cpp),
         {"step_probe", false} (native_tuning_fields.h), the step_probe entry (contract/serving.toml), the step-probe key
         (gen_fixture_presets.py, session_fake_engine.cpp), the RSC30 plan-key case (manifest_writer_v3_test.cpp), the
         step_probe assertion (native_fleet_config_test.cpp); move test_rad0090_step_probe.py into the archived package's tests/;
         test_rad0085_recorder.py and test_rad0086_tier_tail_attribution.py: expected tier-offload order without rad0090;
         MRC09 notes: rad0090 archived by RUM53 A
all:     archive/ARCHIVE.md: one row each (final state, 2026-12-xx, reason = no live user, successor none, evidence = SUMMARY.md)
         docs/reference/engines/radiance/ENHANCEMENTS.md: regenerate (rows go)
         ledger event (change-class patch-lifecycle or docs)
```

### B1. Merged rad0032 + rad0033 launch-argument edits (pseudo code against v2.10.1)

```python
# in the merged package's patch.py
FOR branch, closer in (("r4dchain_ar_twoshot_wide_exact", ")\\"), ("r4d_ar_twoshot_wide_exact_kernel", "))")):
    Edit(id=f"ts3-launch-args-{tag(branch)}",
         anchor=re.escape("(unsigned int*)gate_ctr, np, (long long*)timeline" + closer),   # one statement; expect_matches=1 after scoping to the branch
         text="(unsigned int*)gate_ctr, np, (long long*)timeline,\\\n (int)ts_fuse, ts_once ? (int4*)my_scratch : nullptr /* BC_VTP36_TS3_LAUNCH_ARGS */" + closer,
         guard="BC_VTP36_TS3_LAUNCH_ARGS", max_span_lines=2)
# the two branches differ only in the closing token, so each anchor is unique without a long regex
Edit("ts3-kernel-params", anchor=<R4D_ARTS_PARAMS define line>, append ", int fuse, int4* once_self")   # both kernels take them
Edit("ts3-kernel-args",   anchor=<R4D_ARTS_ARGS define line>,   append ", fuse, once_self")
# rad0032's edits in order: axes x N tables, args, entry, lifecycle, wrapper, body (pieces/fuse); then rad0033's: args, entry, body (kself/once), r4d.h
# patch.toml: requires = ["rad0024_ts3_decode"]; units = ["r4d_ar_twoshot_Nrank_exact"]; plan-ids = ["VTP36"]
```

### B2. rad0051 fence (both files with one helper)

```python
def _fence(path, sig_lines: str, next_def: str, header: str, tag: str) -> FilePatch:
    return FilePatch(path=path, language="none", edits=(
        Edit(id=f"b16-{tag}-fence-begin", anchor=re.escape(sig_lines), mode="insert_before",
             text=f"#if 0 /* BC_B16_UPSTREAM_TEMPLATE_BEGIN (rad0051 {tag}) */\n",
             guard=f"BC_B16_UPSTREAM_TEMPLATE_BEGIN \\(rad0051 {tag}\\)", expect_matches=1, max_span_lines=sig_lines.count("\n") + 1),
        Edit(id=f"b16-{tag}-fence-end", anchor=re.escape(next_def), mode="insert_before",
             text=f"#endif /* BC_B16_UPSTREAM_TEMPLATE_END */\n#include \"{header}\"\n",
             guard=re.escape(f'#include "{header}"'), expect_matches=1, max_span_lines=1),
    ))
PATCHES += (
    _fence("libr4d/r4d_attn_prefill_h256_gqa6.hip",
           "template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT, int WIN = 0>\n__global__ __launch_bounds__(NWARPS * 32)\nvoid r4d_attn_prefill_kernel(const R4DArgs a)\n",
           <first line after the template at v2.10.1: read from the target>, "bc_b16_prefill_impl.h", "prefill"),
    _fence("libr4d/r4d_attn_decode_h256_gqa6.hip",
           "template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,\n         int WIN = 0>\n__device__ __forceinline__\nvoid r4d_attn_decode_body(const R4DArgs& a, int splits)\n",
           "// Vectorised merge, used by the h256 launcher", "bc_b16_decode_impl.h", "decode"),
)
# _verified_owned_source(): delete; read the headers with Path(__file__).with_name(name).read_text()
```

### B1: merged launch-arg edit (rad0032_ts3_duplex/patch.py, KERNEL)

```python
_TS_TAIL = r"\(unsigned int\*\)gate_ctr, np, \(long long\*\)timeline(?=\)+[ \t]*\\?\n)"

Edit(
    id="ts3-launch-args",
    anchor=_TS_TAIL,                  # every emit branch of R4D_AR_TS_LAUNCH_F: 1 at the pin, 2 at v2.10.1
    mode="replace_all",
    text=("(unsigned int*)gate_ctr, np, (long long*)timeline, (int)ts_fuse,"
          " ts_once ? (int4*)my_scratch : nullptr /* BC_VTP36_TS3_LAUNCH_ARGS */"),
    guard=r"BC_VTP36_TS3_LAUNCH_ARGS",
    expect_matches=None,              # count differs by revision; the guard makes it idempotent
    max_span_lines=1,
    rationale="VTP36: fused step and write-once pointer on every two-shot emit branch",
)
```

If `replace_all` rejects `expect_matches=None`, use two edits with `occurrence=1` and `occurrence=2`, and add `applies_if=r"r4dchain_ar_twoshot_wide_exact"` to the second so it only applies where the chained branch exists. The kernel parameter list edits (`R4D_ARTS_PARAMS` / `R4D_ARTS_ARGS` in rad0032's KERNEL edits) already add `int fuse, int4* own` to both the chained and plain kernels. Check during implementation that v2.10.1's `r4dchain_ar_twoshot_wide_exact` forwards those macros; if it does not, add one anchored edit on its parameter list.

```python
# rad0032_ts3_duplex/patch.py, after the merge
ROWS = FilePatch(path="libr4d/r4d_rows.cpp", language="none", description="VTP36 three-rank two-shot axes",
                 edits=_ROWS_0032 + _ROWS_0033)           # _ROWS_0033 = rad0033's ROWS edits, ids unchanged (ts3o-*)
ARGS = FilePatch(path="libr4d/r4d_args.h", ..., edits=_ARGS_0032 + _ARGS_0033)
ENTRY = FilePatch(path="kernelcommon/rad_ar_entry.h", ..., edits=_ENTRY_0032 + _ENTRY_0033)
KERNEL = FilePatch(path="libr4d/r4d_ar_twoshot_Nrank_exact.hip", ...,
                   edits=tuple(e for e in _KERNEL_0032 if e.id != "ts3p-launch-arg")
                         + tuple(e for e in _KERNEL_0033 if e.id != "ts3o-launch-arg") + (TS3_LAUNCH_ARGS,))
HEADER = FilePatch(path="libr4d/r4d.h", ..., edits=_HEADER_0032 + _HEADER_0033)
PATCHES = (ROWS, ARGS, ENTRY, ENTRY_OWNED, KERNEL, HEADER)
```

The module docstring combines both packages' descriptions. SUMMARY.md and README.md are concatenated under two headings, and rad0033's evidence/ folder moves into rad0032/evidence/ts3_once/.

### B2: see RUM55 code sample S1 (fence + `_owned_source`).

## Files

Addition A: engines/radiance/recipes.toml; engines/radiance/patches/archive/{ARCHIVE.md, rad0023_ar_timeline/, rad0042_kv_b16_selftest/, rad0090_step_probe/}; engines/radiance/patches/naming-exceptions.toml; engines/radiance/model_constant_guard.toml; tools/lab/radiance/ar-timeline.py (deleted); docs/reference/tooling/TOOL_DISPOSITION.md; tools/tests/patch/{test_vtp31_ar_timeline.py, test_rad0090_step_probe.py} (moved into the archived packages), test_rad0085_recorder.py, test_rad0086_tier_tail_attribution.py; engines/radiance/components/serving/{native_fleet_config.cpp, native_fleet_config_test.cpp, native_tuning_fields.h, contract/serving.toml, gen_fixture_presets.py, session_fake_engine.cpp, manifest_writer_v3_test.cpp}; docs/reference/engines/radiance/ENHANCEMENTS.md; docs/planning/active/run-dense-27b-virtual-tp/VTP36.md; docs/planning/active/run-measurement-records/MRC09.md.
Addition B: engines/radiance/patches/rad0032_ts3_duplex/ (merged), rad0033_ts3_once/ (to archive), rad0051_b16_kv_kernels/{patch.py, bc_b16_prefill_impl.h, bc_b16_decode_impl.h, README.md}, engines/radiance/patches/unit-sharing.toml, the triage repair list.

## Validation

Additions A and B (card-free, before any card):
- `PYTHONPATH=tools python3 -m bigcherry --engine radiance patch-rebase-check --all` against v2.10.1 and every recipe source (radiance-native, radiance, radiance-diag, radiance-routing-evidence, radiance-vtp44-evidence): archived ids are not discovered, and the remaining sets resolve their requires.
- `PYTHONPATH=tools python3 -m bigcherry --engine radiance pin-triage v2.10.1 --json`: the manual list loses the rad0033 entry (merged into one rad0032 repair) and the two rad0051 regex entries (replaced by four bounded anchors that apply or report verified). rad0081's entry stays until repaired.
- B1: composed source of r4d_ar_twoshot_Nrank_exact.hip is byte-equal for (old rad0032 + rad0033) and (merged package) at the current pin; at v2.10.1 both R4D_EMIT branches carry the two arguments. The libr3d-bc collective rows test passes.
- B2: at the current pin, composed prefill/decode units equal the old composition apart from the fence lines (upstream text compiled out, not deleted); syntax gate and components-build pass; then unit harness attn_prefill_i8 and attn_decode_i8 families on gfx1100 and gfx1201 (hash equal to the installed release, resources not worse).
- A: serving component tests and tools/tests/patch pass after the deletions; patch-lint clean.

## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

2026-12-19 precondition (owner): the tree is main-only before the bump starts and at most five worktrees are active at any time; see BRC07. N4 and the private enqueue deletion are merged; RUM26 C1 (#3183) is merging, C2 and C4 card runs continue.

2026-12-19 owner-approved additions, to cut the patches carried into the bump.

A. In step 1, check for a live user of each of these diagnostic or optional patches and archive (unchanged, with ARCHIVE.md) those with none: rad0081 tier verify (one of the 10 manual repairs), rad0023 timing trace, rad0042 KV self-test, rad0085 recorder, rad0090 step probe. All are listed in a recipe today. Tests of rad0086 and rad0090 refer to rad0085, so check that dependency before archiving it.

B. In step 3, merge patches that move together while repairing their anchors: rad0032 with rad0033 (three-rank collectives, same file, one manual repair each), and the two manual anchors in rad0051.

Moving our kernels out of upstream library files is a separate item and does not hold the bump.

2026-12-19 additions detailed (Detailed Solution, Code Samples, Files, Validation). A: archive rad0023, rad0042 and rad0090; keep rad0081 (production-composed, rad0082 requires it and the serving contract carries --kv-tier-verify) and rad0085 (MRC09's engine attachment; rad0086 requires it). The bump keeps rad0081's manual repair. B1: the merged package keeps the id rad0032_ts3_duplex, with no rename. 'renamed rad0032_ts3_twoshot: see open question' in Detailed Solution is withdrawn. B2: fence upstream's two templates with #if 0 between short anchors instead of the 750-line regexes, and remove rad0051's sha256 identity check. The lasting fix is RUM55 C6a. Open: whether the #if 0 fence lexes cleanly over the v2.10.1 text (checked by the syntax gate); whether the owner keeps MRC09's 'preserve rad0090' note over addition A.

2026-12-19 owner decision on diagnostic patches (supersedes item A above and any step that archives rad0090): one-off diagnostics are archived, reusable ones move into the recorder component or the unit harness, and no diagnostic stays a standalone patch in the long run. At this bump archive rad0023 (with the lab script that reads its timelines) and rad0042 (any KV check still needed goes into the unit harness). rad0081 and rad0085 stay. rad0090 and rad0044 stay for this bump; their move is tracked in MRC09.

2026-12-19: do not archive rad0054 or rad0053 whole. A trial removal showed that rad0054 supplies the base E4M3 (kv-cache-dtype fp8) paged attention launchers, not only the optional prefill mode: without it the gfx11 owned attention units in libr3d-bc fail to compile (r4d_rad_attn_prefill_h256_fp8 and r4d_rad_attn_decode_h256_fp8 undeclared). A release config (qwen27b-tp3-long-q8-fp8) sets kv-cache-dtype fp8. Retiring the V4/K6 formats and the prefill mode needs the base fp8 rows split out first; rad0054 requires rad0053. The rest of the trial (serving setting, owned prefill rows, guard entries, tests) passed patch-lint and the patch, release and core tests.

2026-12-19: B1 text corrected; the package id stays rad0032_ts3_duplex (the earlier rename line is withdrawn). A is closed apart from the fp8 dependency in RUM55 S4/S5.

Port started on local branch node/bump-port-ts3 (not to be shipped before the bump): rad0017, rad0032 and rad0033 attach to v2.10.1 with rad0021 and rad0024, and libr4d's twoshot unit, r4d_rows.cpp and r4d_ar_entry.hip compile. Upstream launches through R4D_EMIT, once chained and once plain, so each launch argument has one edit per launch. Follow-up: upstream 2.10 wakes peers when a rank fails during all-reduce setup (rv_fail_impl, RvFailGuard); rad0017's replacement section lacks it, as our current build does.

2026-12-20: pin-bump v2.10.1 completed (build, component tests, hardware checks, CPU smoke). Open before close: unit-harness proof of the hand-ported libr4d-bc IQR GEMM change; Gate E on the published release (compare 2090.34.0); rad0077 (untested, not built) no longer anchors; upstream changed the decode down-projection grid thresholds, which the served int8 rows pick up.

2026-12-22 (AEDT): superseded. 2.10.1 was never released; the pin went to 2.11.0 (#3258, release 2110.0.0, Gate E row #3275). Not shown done under this item: the unit-harness proof of the hand-ported libr4d-bc IQR GEMM change, and re-anchoring or retiring rad0077 (listed in RUM64-coverage).

## Slices (2026-12-19)

1. **B2 = RUM55 S1** (basic). Accept: compose syntax for both archs and the package tests pass.
2. **B1, merge rad0033 into rad0032** (intermediate). Accept: compose `--compile syntax` for gfx1100 and gfx1201 passes, and the composed `r4d_ar_twoshot_Nrank_exact.hip` is byte-identical to today's composition apart from the guard-comment text (diff the trees from `materialize_tree` before and after). test_vtp36_ts3_allreduce.py and patch-lint pass, recipes no longer name rad0033, and the ARCHIVE.md row is added. No card: unchanged kernel code, provable by the tree diff.

## Corrections and merge code, 2026-12-19 (replaces additions A and B1 above where they differ)

**A (diagnostic patches), corrected state.** rad0023 and rad0042 are archived (#3219). rad0081 and rad0085 stay. rad0090 and rad0044 stay through the bump; MRC09 records why neither can move into the recorder under its current contract (see MRC09). rad0054 and rad0053 are not archived whole until RUM55 S4 has moved the base fp8 launchers (RUM55 S5). Nothing else is open under A.

**B1 (rad0032 + rad0033), corrected.** The merged package keeps the id and folder `rad0032_ts3_duplex`; no rename. rad0033 is archived unchanged with an ARCHIVE.md row whose successor is rad0032. The merge is mechanical:

- Its patch.py holds both packages' FilePatches per file (ROWS, ARGS, ENTRY, ENTRY_OWNED, KERNEL, HEADER), with rad0033's edits appended after rad0032's in each.
- The two chained launch-arg edits (`ts3p-launch-arg`, then `ts3o-launch-arg` anchored on the first one's output) become one edit, `ts3-launch-args`, with `replace_all` over every emit branch. At the pin the macro `R4D_AR_TS_LAUNCH_F` has one emit. At v2.10.1 it has two (chained `r4dchain_ar_twoshot_wide_exact`, which ends in `timeline) \`, and plain, which ends in `timeline))`). One edit covers both, which repairs the v2.10.1 manual triage entries for rad0032 and rad0033 together.
- rad0033's axis edit anchored on rad0032's `BC_VTP36_TS3P_AXES_*` comment folds into rad0032's `_axes()`, so `ts_once` is declared in the same block.
- patch.toml: `plan-ids = ["VTP36"]`, `requires = ["rad0024_ts3_decode"]`, and one `units` entry. recipes.toml drops rad0033 from every set. unit-sharing.toml loses one layer. tools/tests/patch/test_vtp36_ts3_allreduce.py keeps its assertions under the merged id.

**B2 (rad0051's two manual anchors).** These are the fence in RUM55 S1, checked at both revisions: compose `--compile syntax` passes at the pin for gfx1100 and gfx1201, and it applies and lexes at v2.10.1. The same slice deletes the sha256 identity check.

## Additions A and B (owner-approved 2026-12-19), worked out 2026-12-19

This section covers only the two additions. The rest of the bump is in Steps. Evidence comes from recipes.toml, patch.toml requires, a repo-wide search (archive and dated evidence excluded), active plans, and pin-triage v2.10.1 --json.

### A. Live-user check of the five diagnostic or optional patches

| patch | recipes | live users found | manual at v2.10.1 | verdict |
|---|---|---|---|---|
| rad0081_tier_verify | serving-core (production) | rad0082_kv_cache_method requires it, and several of rad0082's anchors contain rad0081's text (BC_RSC26_TIER_VERIFY_*). The serving component carries --kv-tier-verify end to end: contract/serving.toml (/spec/resources/host/kv_tier_verify), bc_serving_managed_bind.cpp, xbigcherry.cpp, serving.cpp, manifest_writer.cpp, v2/engine_admission.{h,cpp}, v2/s10_resolver.cpp, plus native_config_manifest_test.cpp and session_test.cpp (asserts host.kv_tier_verify). tools/lab/rsc30-reply-stability/make-arms.py uses it. rad0082's promotion evidence rests on its checks (82,428 and 1,209,471 verify checks). | yes: core/runtime/tierexec.cpp tier-verify-tierexec-1 (anchor went greedy; upstream edited the anchor, our edit carried over) | KEEP. It is not a diagnostic: it is a production-composed feature (off by default) with a serving contract and a dependent production patch. Archiving it would mean removing a serving option, re-anchoring rad0082 and dropping the restore-correctness check used in soaks. Repair the one anchor in step 2 (narrow it to the getenv line that rad0081 replaces). |
| rad0023_ar_timeline | ar-timeline set, source radiance-diag only | No config, build lane or production source. Planned user: VTP36 (pending) step 2 profiles phases with rad0023/rad0031 (rad0031 is already archived). tools/lab/radiance/ar-timeline.py exists only to read its files (TOOL_DISPOSITION: TRANSITIONAL). Test: tools/tests/patch/test_vtp31_ar_timeline.py. naming-exceptions.toml has 4 entries. No patch requires it. | no | ARCHIVE. VTP36's candidate already shipped (the configs pin ts_*). Step 2 is profiling that can use --profile-ops; if it needs the timeline again, revive the idea as a new patch identity. |
| rad0042_kv_b16_selftest | rad0042-diagnostic set, source radiance-vtp44-evidence only | No config, lane or tool. model_constant_guard.toml has two entries (an [[allow]] and a [[name_allow]]). Mentioned in rad0051/rad0052 READMEs (history). It requires rad0053; nothing requires it. | no | ARCHIVE. The unit harness attention families replace it as the B16 proof (RUM55 C6). |
| rad0085_recorder | experiment.tier-offload only | rad0086_tier_tail_attribution requires it, a code dependency (bc::recorder::Session and BC_RECORDER_CMAKE in rad0086's edits). rad0090 requires it. MRC09 (active, P1) has it as its engine attachment, and that plan's 2026-12-04 note says to preserve the experiment recipes and rad0090. The recorder component (engines/radiance/components/recorder) and engine.toml repo-paths exist for it. The serving session proxies /admin/recorder/snapshot (session.cpp, session_fake_engine.cpp, session_test.cpp); bc-serve records a missing endpoint as unavailable, so nothing breaks without it. Tests: test_rad0085_recorder.py, test_rad0086_tier_tail_attribution.py. | no | KEEP. It has a live planned user (MRC09) and a dependent patch (rad0086). It costs the bump no manual repair. Revisit when MRC09 is decided. |
| rad0090_step_probe | experiment.tier-offload only | No config sets step-probe. The serving component has a compile-time optional pass-through: native_fleet_config.cpp authored_step_probe (if constexpr requires cfg.step_probe) and its report field, native_tuning_fields.h, contract/serving.toml (/spec/processes/engine/tuning/step_probe), gen_fixture_presets.py, session_fake_engine.cpp, manifest_writer_v3_test.cpp (the plan-key case), native_fleet_config_test.cpp. Package test: tools/tests/patch/test_rad0090_step_probe.py. test_rad0085_recorder.py and test_rad0086 assert the tier-offload order. MRC09's note asks to preserve it (agent review RV9814, not owner). No patch requires it. | no | ARCHIVE, deleting the serving pass-through (no legacy readers). Update MRC09's note in the same PR. If the owner wants MRC09's preservation note to win, keep it: it costs no manual repair. |

Result: archive rad0023, rad0042, rad0090; keep rad0081 and rad0085. One of the 10 manual repairs is rad0081's, and it stays.

### B. Merges

B1. rad0032 + rad0033 become one package. Both edit the same five files (libr4d/r4d_rows.cpp, r4d_args.h, r4d.h, r4d_ar_twoshot_Nrank_exact.hip, kernelcommon/rad_ar_entry.h). rad0033's ts3o-launch-arg anchors on text that rad0032 writes ('(int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG */)'). That is why triage reports rad0033 as 'applies only after an earlier edit that is manual'. At v2.10.1, upstream's launch macro R4D_AR_TS_LAUNCH_F has two R4D_EMIT branches (chained r4dchain_ar_twoshot_wide_exact and plain r4d_ar_twoshot_wide_exact_kernel). Each ends in 'np, (long long*)timeline)', and the chained form is new. So the old single-site anchor straddles the change. The merged package keeps id rad0032_ts3_duplex (renamed rad0032_ts3_twoshot: see open question) and carries rad0033's edits after its own, with one launch-arg edit per branch writing both arguments. The kernel parameter macro R4D_ARTS_PARAMS/ARGS gains fuse and once once, so the chained kernel forwards them too. rad0033 is archived unchanged, with successor = the merged package. unit-sharing.toml's r4d_ar_twoshot_Nrank_exact layers lose rad0033. The configs' tune-pin does not change.

B2. The two rad0051 manual anchors (b16-prefill-typed-hook in libr4d/r4d_attn_prefill_h256_gqa6.hip, b16-decode-typed-hook in libr4d/r4d_attn_decode_h256_gqa6.hip) become one shared mechanism. Both replace an upstream template definition with our impl header through an unbounded (?s).* regex. At v2.10.1 the prefill one matches 0 times and the decode one goes greedy (807 lines, limit 750). Do not raise the limit. Replace each with two short anchors that fence upstream's definition and one include:
- begin: the template's signature lines (3 lines, exact) get '#if 0 /* BC_B16_UPSTREAM_TEMPLATE_BEGIN (rad0051) */' inserted before them;
- end: the first line of the next upstream definition (prefill: the line after the kernel's closing brace that v2.10.1 has; decode: '// Vectorised merge, used by the h256 launcher') gets '#endif /* BC_B16_UPSTREAM_TEMPLATE_END */\n#include "bc_b16_*_impl.h"' inserted before it.
Upstream's text then stays byte for byte, compiled out. A bump re-anchors 2 x 2 short anchors instead of 750 lines, and a change in the fenced range is visible to triage as a changed fenced region, not a failed regex. The owned impl headers must still be re-merged with upstream's v2.10.1 template changes (prefill +185, decode +230 lines). That merge is the real work of this repair. Record which upstream changes were taken and which were not in rad0051's README. Delete the sha256 '_verified_owned_source' identity check (no-fingerprint rule). The headers are loaded as plain files. The lasting fix, ending the fork so that our template serves only B16 layouts, is RUM55 C6a.

Not verified: whether '#if 0' fencing compiles cleanly over the v2.10.1 template text (skipped blocks must still lex: unmatched quotes or apostrophes in comments are the risk). Check with the composition-anchor and syntax gate before any build. If it does not compile cleanly, the fallback is a rename fence: the begin anchor renames upstream's template to r4d_attn_prefill_kernel_upstream_unused. That is worse: dead code is compiled.

## Change Log

- 2026-12-17T21:09:19.305561+00:00 (created-by): Created by bigcherry-1
- 2026-12-19T00:24:12.441280+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:15:45.836951+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:28:44.132292+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:files, section:validation
- 2026-12-19T10:29:00.365032+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:42:42.338280+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:04:47.975381+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:24:45.117618+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:notes
- 2026-12-19T22:38:16.848412+00:00 (updated-by): Updated: section:notes
- 2026-12-20T06:21:27.042894+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:25.392791+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:31.115720+00:00 (state-transition): State: pending → superseded
