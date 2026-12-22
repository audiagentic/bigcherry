---
id: WSL01
order: 1
plan: run-workspace-lifecycle
state: superseded
created-at: '2026-10-19T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: M
---

# Standard work-root layout and one run-directory template

## Description

Owner direction 2026-10-19: build and test in standardised folder structures with common templates, and clean up automatically once what we need has been extracted. Today runs land in ad-hoc
directories (4,635 entries under runs/, 554 build and 618 source directories, one-off output folders named by hand) so nothing knows what is safe to remove.

Define ONE layout under the work root and ONE way to create a run:

    work/
      builds/<lane>/<plan-id>/            build outputs, keyed by plan id (existing)
      sources/<slice-id>/                 materialised sources (existing)
      runs/<kind>/<run-id>/               every experiment, benchmark, acceptance, sweep, capture
      cache/                              tune caches, KL references, ccache (size-capped, rebuildable)
      evidence-hold/                      harvested bundles waiting for the repo (small)
    run-id = <yyyymmdd-hhmmss>-<topic>-<short-hash>;  kind in {ab, accept, stream, replay, capture, kl, profile, build, bump, release}

Every run directory carries run.manifest.json, written by the command that made it (never by hand): purpose, plan item, engine, command line, builds used (plan ids), inputs (configs with hashes),
host and device summary, start and end, exit state, size, and the harvest and retention fields (WSL02, WSL03). One function (paths.run_dir(kind, topic)) creates it; commands and the lab launchers use
it, and a check rule rejects a command that writes a run output outside it.

## Steps

1. Specify the layout, the run-id rule, the manifest schema (versioned JSON) and the kinds; document in docs/reference/build.
2. Implement paths.run_dir and the manifest writer and reader; migrate ab-benchmark, accept, stream-bench, build, pin-bump, pin-release and the replay sweep to it (every caller, no old path left).
3. Run template: `bigcherry run new <kind> <topic>` creates the directory, manifest and a README stub (question, inputs, outputs, runtime, safety), replacing hand-made folders.
4. Lint: no hand-named run output directories in lab scripts; lab launchers must call the run template.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Offline tests for layout, id uniqueness, manifest round trip and schema versioning; one real ab-benchmark and one accept run produce a manifest that names their builds and configs.

## Effort & Risk



## Standards



## Acceptance Criteria

**Transferred WSL05 acceptance (independent gate):** WSL01's single bigcherry run new/paths.run_dir versioned manifest command must offer composed templates for ab-benchmark, accept, stream, replay and capture, building on the existing tools/lab/_template and the one run kind/ID/atomic-manifest writer. A generated experiment includes configuration from the owning component/setting, native bigcherry-only execution entry, single-variable-per-arm identity and input digests, declared harvest analysis/evidence README skeleton, explicit run/lease/session/provenance and retention lifecycle, no copied fixed-host paths or new launcher. Add offline unit tests for all five template kinds, no duplicate identifier, manifest round trip, exact arm input equality except the intended setting and refusal of unknown/bad run kind; verify one ab and accept example uses real produced manifest and their build IDs. Retire obsolete handwritten helper evidence/capture/sweep scripts only after verified owner replacements in MEN20 and MEN21, and keep WSL02 harvesting/WSL03 retention as their independent owners. No second run template API or manual output path.

## Notes

The v1 schema now also accepts reader-only `legacy` manifests at
`runs/<name>/run.manifest.json` to adopt historical flat runs without moving
contents. See `docs/reference/build/RUNS_LAYOUT.md`; this does not change
the production nested run kinds or imply a legacy run was completed/harvested.

Foundation for WSL02 to WSL06. Existing llama.cpp tuning outputs (artifacts/, tune journals) keep their own schemas but gain a manifest.

CONSOLIDATION 2026-11-22 LAB-AND-SOURCES: WSL05 has one canonical owner: WSL01. WSL05's generic experiment starter copies templates and fills run manifests through bigcherry run new, exactly WSL01's single workspace run creation API; two template owners would duplicate command, path and metadata logic. This is planning consolidation only, not a completed acceptance or release. Historical evidence and current-pin/real-run stop rules remain binding.

2026-11-25 owner direction: no launch manifest, all authored serving configuration YAML, no compatibility shims or legacy backports. docs/design/radiance-native-yaml-launch.md supersedes earlier manifest-launch instructions; completed RUM04/05/06/09/12 evidence is historical, not proof of the new launch path. Existing capture manifests may remain output-only. No new programme or second resolver. Run record/provenance manifest may remain output-only under existing WSL01/MRC06; native YAML bytes, measured results, actual receipts and identities recorded. Never consume capture as serving launch input or generate a new generic launch manifest. Existing run-template semantics unaffected.

2026-11-25 serving/configuration closure sweep: docs/design/radiance-serve-config-review-20261125.md. run.manifest.json stays output-only. Existing session.json/control socket and run-directory receipt expose actual owner/build/model/endpoint/role and power readback; no new registry or launch input. MEN20/21 migrate benchmark attribution; WSL01 template only records exact run/arm inputs and output, not permission to start from capture.

2026-12-19 plan pass: the clause about llama.cpp tuning outputs gaining a manifest is paused with llama.cpp work (docs/planning/LLAMACPP_PAUSE.md) and is dropped from acceptance. Platform pass proposes deprecating WSL01-03 because the harvest/quarantine/retention machinery is barely used (1 manifest in 10 runs) and the owner rule 'evidence by PR, then delete the run' replaced it; decision pending with the owner.

Superseded 2026-12-22 (AEDT), owner decision: scratch is deleted at the end of each stage, and the run format was used in about 1 run of 10. No tool code is deleted by this close. Removal candidates for a later change: `bigcherry run harvest` and core/harvest.py (bench/trace_windows.py, cli/ai_peer_cmds.py and cli/ai_qualification_cmds.py call it and would change), and the run-directory retention rules in core/retention.py (core/build_gc.py also uses that module, so the build clean-up part stays). core/run_manifest.py, core/workspace.py and core/run_records.py have other users and are not candidates.

## Design review (GPT, 2026-10-19) - adopted

- Layout additions: `work/trash/<deletion-id>/` (quarantine, same filesystem as runs/) and `work/objects/sha256/<xx>/<digest>/` (valuable immutable blobs: captures, KL references; not cache).
  Builds have one canonical place (`builds/<lane>/<plan-id>/<build-id>/`); a build run carries a manifest but its output is not duplicated under runs/. A plan id alone is not a build identity.
- Run id = UTC stamp + topic slug + 12 hex of a uuid4; the uuid is the identity, ids are never reused, the directory is created with an exclusive mkdir.
- Manifest v1: run lifecycle, harvest lifecycle and retention are separate fields (`completed` is not `harvested`; `harvested` is not `deletable`). Written atomically (tmp + fsync + os.replace + fsync dir) with a
  generation number; a crashed process leaves `running`, which only reconciliation may turn into `interrupted`.
- First slice (PR #311): core/workspace.py, core/run_manifest.py, core/retention.py (read-only), `bigcherry run new|status`, `bigcherry clean` (dry run only), tests on temporary roots.
  Producer migration (ab-benchmark first, then accept) is the next step, one at a time.

## Reviews

- RV4543
- RV4600
- RV4670

## Change Log

- 2026-11-22T11:26:43.859594+00:00 (updated-by): Updated: section:notes, section:acceptance_criteria
- 2026-11-25T01:41:32.210127+00:00 (updated-by): Updated: section:notes
- 2026-11-25T03:32:57.723609+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:50:21.911248+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:26:03.512647+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:26:03.786235+00:00 (state-transition): State: pending → superseded
