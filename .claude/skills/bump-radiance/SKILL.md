---
name: bump-radiance
description: Triage, port, qualify and release a change to BigCherry's pinned Radiance source. Use for upstream tags, Radiance pin moves and cross-pin compatibility investigations.
---

# Bump Radiance without duplicating its contracts

The source pin and version live in `engines/radiance/recipes.toml`. Work in an
isolated bump worktree; never hand-edit vendor sources or modify tracked files
in the primary checkout. See [PIN_BUMP.md](../../../docs/reference/build/PIN_BUMP.md)
for the orchestrator and [BUMP_COUPLING.md](../../../docs/reference/engines/radiance/BUMP_COUPLING.md)
for the executable coupling checklist. Plans under
`docs/planning/active/patching-radiance-upstream/` own unfinished acceptance;
passing patch application never proves runtime compatibility.

## The order of a version bump

1. Triage (section 1).
2. Port the patches on a dedicated bump branch and run `pin-bump <tag> --through-build` with the lane in section 3.
3. Have a second agent review the engine changes and public summary. Use `bump-run` on that branch (sections 3 to 5).
4. Sync, clean up and record (section 6).

**A bump is not portable by hand.** A branch that ports patches and moves the pin must still end with a `pin-bump`
PASS **on that branch before its PR merges**: only `pin-bump` writes the release record (`releases/<tag>.json`, the
index) that `pin-release` needs. A merged port without it passes CI and then cannot be released. Before merging,
check that `releases/<tag>.json` is in the PR.

## 1. Triage the candidate before moving the pin

1. Read the bump issue's automatic triage comment and linked JSON artifact first.
   Check the exact target commit, current pin, version, `RAD_ABI_VERSION`,
   layout fingerprint and relevant upstream changes. A composition stop is
   a finding to review. If the job failed, rerun the failed job.
   Run `python3 -m bigcherry --engine radiance pin-triage <ref> --compose --json`
   locally only for a different ref, a repair investigation or a failed job.
   Repair suggestions are enabled by default. Use `--no-repair` to omit them.
   A baseline check at the current pin must be `clean`. Native rules for
   sources a managed patch creates are checked after rebase.
2. Diff upstream against the *registered patch targets* and the components'
   `rewrites.txt` / `native/*.rw` anchors. Test the component rewrites against an
   exact-ref `libr4d` archive with `r3_rewrite.py --check`, without disturbing
   the primary vendor checkout.
3. Check every deployed `layouts/radiance/*/*.yaml` against retired or
   changed **model weight encodings, kernel row constraints, KV formats and
   rank-local shape assumptions**. An upstream format retirement is a
   **model-roster migration**, not a reason to resurrect the old kernel:
   MXFP4/block-FP8 retirement requires an approved replacement container.
   For IQ8R, the container's int8 scale group is 256 despite FWHT128;
   per-rank V and FFN widths and offsets must be whole encoding scale groups.
   Check proposed `tp-ownership` splits *before* GPU starts.
   The compile phase also runs the composition gates before the lane build:
   gate 1 (`composition-anchors`, failure code `NATIVE_REWRITE_DRIFT`: every component
   rewrite block against the *patched* source) and gate 2a (`composition-syntax`,
   `COMPOSITION_COMPILE_FAILED`: syntax-only host and device compiles of the units
   the production patches touch, gfx1100 and gfx1201). The same checks run by hand
   as `python3 -m bigcherry --engine radiance patch-compose-check`. Fix the named
   patch or rewrite block; do not loosen a gate.
   The drift phase also checks the units the `libr4d-bc` overlay owns (`origins.toml`): `OWNED_ORIGIN_BLOCKED` (the
   origin cannot be checked or has moved) and `OWNED_ORIGIN_CHANGED` (upstream changed the origin path since
   `last-integrated`) both stop the bump. For a change, merge or review it into the owned source, prove it with
   `unit_harness.py overlay-build` / `overlay-measure`, then set `last-integrated` by hand; never advance it
   without the proof.
4. To see which upstream files carry the most patch attachments, generate the footprint report into scratch:
   `python3 -m bigcherry --engine radiance patch-footprint --out-dir <scratch dir>`. It is information only; nothing
   checks it. Anchor counts are lexical, not semantic coverage.

## 2. Port only surviving changes

Use `engines/radiance/recipes.toml` for the authoritative `[source.*]`
selections. On the new exact upstream source, run rebase checks for **each**
deployed source composition, *then* the catalog-wide check:

```sh
python3 -m bigcherry --engine radiance patch-rebase-check --source radiance-native  # unpatched control
python3 -m bigcherry --engine radiance patch-rebase-check --source radiance
python3 -m bigcherry --engine radiance patch-rebase-check --source radiance-diag
python3 -m bigcherry --engine radiance patch-rebase-check --source radiance-routing-evidence
python3 -m bigcherry --engine radiance patch-rebase-check --source radiance-vtp44-evidence
python3 -m bigcherry --engine radiance patch-rebase-check --all
```

Reconcile `FAILED_NEEDS_RECONCILIATION`, `BLOCKED_BY_DEPENDENCY` and
`QUARANTINED` against the actual upstream diff. A clean `--source` does
**not** cover independent diagnostic or unselected registered patches;
`--all` does not substitute for proof of each exact production composition.
When upstream supersedes a patch, move its **whole package unchanged** into
`engines/radiance/patches/archive/` and add an `ARCHIVE.md` row (reason,
successor and evidence); remove it from recipes and re-run the checks.
Never re-port, rewrite or delete a superseded package for convenience.
See `docs/reference/patches/PATCH_SYSTEM.md`.

Keep remaining changes in managed patches or owned components. Prefer a narrow
typed hook over multiple source-body attachments, without duplicating upstream
policy. For KV kernel registrations use the owned `libr4d/bc_kv_rows.h`
(declared by `rad0056`): a supported
geometry is described in the shared row inventory, with *actual* query/KV
dtype, head geometry, page size and kernel limits; do not pin per-rank heads
or rotary dimensions that the kernel does not require. Run the KV-row
registration fixture and native rewrite gate on any new row.

## 3. Build and verify one coherent identity

```sh
nice -n 15 python3 -m bigcherry --engine radiance pin-bump <ref> \
    --source radiance --build stock --platform linux-radiance --through-build
# After an interrupted phase, use the recorded run:
python3 -m bigcherry --engine radiance pin-bump <ref> --resume --through-build
```

The pause leaves the hardware checks pending. For an experiment use the same `--experiment NAME` on
both commands. Commit the port and get the reviewed commit ID. Keep the summary outside the checkout.
Source the environment below, then preview the phases with `--dry-run` before running this detached.

```sh
python3 -m bigcherry --engine radiance bump-run "$tag" --old "$installed" \
    --reviewed "$reviewed" --reviewer "$reviewer" --summary @"$summary"
```

`--through record` stops after local release notes and before pushing. Use `--record-step ITEM/NUMBER`
for each plan step covered by qualification. Keep the tested build and the run directory under
`artifacts/bump-run/<tag>/` until publication. Resume with the same command after fixing a stop.
Engine changes need another review. After a GPU fault the lead must clear the cards before `--health-checked`.

The declare phase also handles the release line: when the new pin's release major (2.2.0 is 2020) differs from the
release-please manifest's, it sets the package's `release-as` in the pin commit, and the release-please workflow
removes it after the release (`tools/bigcherry/release/release_line.py`). Nothing to do by hand; a missing or stale
key fails `tools/tests/release/test_release_line.py`.

`<ref>` is the upstream **tag** (`v2.4.1`): it keys the release record. For Radiance, `pin-bump` writes the resolved
**commit** into `pinned` and every component's `built-against`. It moves the primary checkout's ignored
`vendor/radiance` to the tag; that is intended. If you port with a private source checkout, fetch the tag into
`vendor/radiance` too, or `pin-status` and `pin-release` cannot resolve the pin. Run it detached with
`tools/env/bigcherry-env.sh` sourced, `PYTHONPATH=tools`, `nice`, and `TMPDIR` in the task scratch.

Follow the reported phase failure, rather than bypassing it. The drift gate
checks component coupling and native rewrites; the compile gate rebuilds
components, checks exported plugin ABI **and layout fingerprint**, and runs
component CTests. Follow with lane build, CPU smoke and the exact patch
application/idempotence tests. All six component `built-against` identities,
the pin, runtime SDK, kernel roster and bundle digest must match.

The serving wire is **edition 3 only**. The single flat registry is
`engines/radiance/components/serving/contract/serving.toml`; generation
produces `generated/v3` schema/codec/fingerprints. Run `bc_contract_check`
and the component tests that verify generated fingerprint equality and v3
reader/writer/stored replay. Do not introduce a second native option mapping,
an old-edition reader or a parallel manifest index.

Every managed serving config is one native `NAME.yaml` with a closed
`x-bigcherry` section. Upstream-owned options stay in the native YAML;
BigCherry intent lives only in `x-bigcherry`. Inspect **all** shipped YAMLs
offline, with the matching candidate engine and `bc-serve explain NAME
--native-config layouts/radiance/test/NAME.yaml --model-root ${BC_MODEL_ROOT}
--engine-binary <candidate-binary> --json`, then validate variant/roster
consistency. No catalogue, layout file, `--layouts` or managed-start
`--set` projection is involved. Fresh resource admission and the live room check run on every start, including
a start that reuses a stored plan.

Pass the platform's absolute work root as `--work-root ${BC_WORK_ROOT}` to
enable the named-config store at
`${BC_WORK_ROOT}/cache/named-configs/`: a named start reuses the last measured
manifest of its config, keyed on the resolved settings, the ordered cards and
VRAM, the power profile, the config inputs and the model's path, size and
mtime. The model is never read, and the engine, helper and bc-serve builds are
provenance, not part of the key. Without `--work-root` every start measures.
A start under a new build or prefix carries the stored measurement and re-seals
it (`plan_carried_from` records the source, `carried-from.json` is written, no
measuring engine runs); only a start with no stored manifest to carry measures.
Never reuse historical free-VRAM estimates as static identity. A reused plan
is protected by admission: it runs on every start, and the engine refuses a plan
that does not fit.

Record ONE fresh measurement per new build, in a separate work root, and report
how its plan differs from the previous build's (it does not gate the A/B).
Parity arms of one comparison share a work root, so both run the same measured
plan.

### The full card-free suite, before the PR

`pin-bump`'s gates do not cover every test that names pin-dependent content. Run all of
`tools/tests/{core,release,hardware,patch,campaign,lab,bench}` and `tools/tests/test_docs_catalog.py` locally
(`pytest -n 4`) and fix failures before pushing; CI finds them one push at a time. A port commonly leaves stale:

- the release's `build-patch-sets` in `config/release.toml` and the expected diagnostic-only patch sets;
- patch anchors and output digests asserted by tests (`tools/tests/patch/test_radiance_patch_packages.py`
  records each patched file's blob prefix);
- tests that look for a string in a patch after the code moved to an owned component;
- generated lab config arms (regenerate from the job file after any base-config change);
- the enhancement catalog (`python3 tools/docs/generate_engine_enhancement_summaries.py`) and the pinned version
  stated in `README.md` and the Radiance reference README;
- accepted release-line overrun majors that the new pin has passed.

A PR title or body never carries `!` or `BREAKING CHANGE`: it would raise the release major, which is the pin's
version (2.4.1 releases as 2041.x). A CI stage that fails only on fetching the upstream repository is re-run
(`gh run rerun <id> --failed`).

## 4. Qualify on leased hardware before publishing

`bump-run` runs the card-free suite and reports any wave capacity or spill regressions from the
kernel scanner (by hand: `python3 tools/lab/radiance/wave_scan.py "$installed" "$candidate"`; follow up each listed row
that a production layout selects, as in [RUM82](../../../docs/evidence/2026-12-30-rum82.md#cause-a-lost-wave-slot)). It takes leases by phase, checks every production layout, resumes `pin-bump` for
the kernel replay and numeric checks, and runs quality before quiet timings and the model switch.
Review a loss using the logged figure and comparison table. A decision needs both
`--accept LAYOUT/CHECK=PLAN-ID` and `--accepted-by LAYOUT/CHECK=NAME`. Only the owner can accept
a decode loss, recorded with `NAME=owner`. For a missing quality reference supply the reference and resume.

For manual diagnosis, the underlying comparison command is

```sh
python3 tools/lab/radiance/comparison_gate.py --old "$installed" --new "$candidate" --out "$results" \
  --model-root "$BC_MODEL_ROOT" --work-root "$BC_WORK_ROOT"
```

The gate takes the GPU lease. Use `--dry-run` to inspect the plan. Keep the same `--out` to resume after a
stop. Exit 2 means some checks remain. Resolve a failure before publishing. A later candidate of the same
bump can use `--carry-from "$earlier"` with the same installed baseline. Use `--format-changed` when
engine arithmetic changed. See `docs/reference/build/RELEASES.md` for the graph and launcher options.

After quality, `bump-run` fills the production 27B's largest context once under the default power profile,
leaving 128 tokens for the reply. Allow about 20 minutes. A minute without prefill or decode progress
stops the run as a fault. The hidden word at this length is diagnostic only.
For a manual comparison add `--soak-27b`. The gate saves the result and carries it when the 27B is unaffected.
Any fault or stall fails this check. For a decode loss, first compare the engine log line
"the cache can grow to N GiB a card" between builds. A smaller GPU cache can slow warm rounds first.

Tooling rules on hardware:

- Radiance tools (`rad-kbench`, the engine) enumerate cards themselves and ignore `ROCR_VISIBLE_DEVICES`, so a
  per-card lease does not contain them: take the whole `gpu` lease. `rad-kbench --record` opens a card too, and
  recording a Flash-Next fixture is impractical (CPU reference answers per shape); the shipped fixture is the 27B's.
- Never run `llvm-objcopy`, `llvm-objdump --offloading` or the offload bundler on a file in an install or a build:
  they write beside or **over** their input (`objcopy --dump-section` without an output rewrites it). Copy to scratch
  first.
- A diagnostic tool moved out of the production composition (the step-phase trace) needs a `radiance-diag` lane;
  an older `bc-serve` refuses YAML keys added later, so give each build the configs of its own commit.
- A regression is investigated: first reproduce it interleaved in one session, then compare the changed-symbol list
  and the dispatched kernels. Accepting one is an explicit lead or owner decision, recorded with its size and the
  plan item that tracks it.

Run the **entire deployed YAML roster** from the installed, relocatable
runtime: offline explain, measured start, health, short completion, stop/drain,
and a second named start with `--work-root` (the reuse path). Exercise engine-only, helper-on and
mixed-rank topologies where the roster advertises them. Check ordinal order,
code objects, exact collective rendezvous and host/VRAM admission. Fix a
shared planner defect in the measured owner, not by adding per-config
headroom constants.

Only after runtime, short quality, paired performance and installed-bundle
gates pass: record evidence and use the release workflow in
`docs/reference/build/RELEASES.md`. Do not push or publish as part of
read-only triage.

## 5. Release

After qualification, `bump-run` promotes any reviewed experiment and compares the rebuilt code
with the tested code. A change stops with `CODE_CHANGED` and needs new measurements. The command
writes the evidence and calls `pin-release` on the bump branch. The suite runs again before the push.
Green required checks allow the merge. A `release:hold` label stops publication at `HELD`.
Once the release is available, Gate E checks the archive and the figures go into a separate docs PR.
If the page check stops, resume with the same arguments to reuse the passing Gate E row.

`--summary` supplies the public release text. Start with a `## ` heading and keep it within
2,500 characters and 35 lines. Keep paths, plan IDs and gate output in the internal evidence.
Switching the production service remains a separate owner or lead action.

## 6. After the release: sync and clean up

Once the release PR is merged, the bundle published, and installed bundle
smoke passes (`bc-release install`, `verify`, then a start):

1. In the **primary** checkout run `git fetch` and `git pull --ff-only` only,
   never edit; then `python3 -m bigcherry --engine radiance pin-status` must
   report the vendor clone consistent with the new pin.
2. Close the bump's gateway sessions and cancel orphaned requests, then
   `audiagentic worktree finish` each task worktree (`abandon TIP` only after
   confirming its commits are in the merged branch; archive scratch first).
3. Rename a branch that `audiagentic worktree start` prefixed with the account
   name before its first commit.
4. Record the pin move in the plan and the ledger, and move unfinished work to the next release's plan item.
5. Before closing, add what this bump taught to this skill (rules) or the PIN_BUMP.md Radiance subsection (the why),
   and prefer fixing the tool over documenting a workaround.
