---
id: RSC52
order: 4
plan: run-serving-configuration
state: completed
created-at: '2026-12-23T22:59:13.567095+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P0
---

# Layouts outside the release: one folder, updated from main, that any installed engine reads

## Description

Owner, 2026-12-24: "We should not be tying layouts to a release. Releases are the engine and our additions, not configs and layouts."

Today a release packs every layout and the expert heat files they name. An installed engine reads its own copy. So each layout change produces a new release, and a layout can only reach a user with a new engine.

**After this item:**

- All layouts live in one folder of the repository, `layouts/radiance/`, outside `engines/`.
- A release holds the engine, helpers, kernels and card facts. It holds no layout, no heat file and no fallback copy.
- An installed engine reads layouts from one folder on the host, updated from main by one command.
- A layout may state the oldest release it works with. An older engine refuses it with a clear message.
- Layout changes cause no release, no version bump and no engine build.
- Saved launches, measured plans and calibrations are found again. Nothing is measured anew because a file moved.

Which layouts exist and which are production is RSC50.

## Steps

One PR each. Owners are proposals.

- [x] **1. Move the files.** bigcherry-4. #3632 and #3680 are merged, so it can start. `layouts/radiance/` as below, all readers in the repository changed, heat marker renamed. The packer still packs from the new place, so nothing changes for users yet. M.
- [x] **2. Engine tests stop depending on committed copies of layouts.** bigcherry-4, in the same PR if it stays readable. S.
- [x] **3. bc-model and image** (dashboard repository). Agentbox owns the dashboard changes. The installation and handoff checks are in Notes. bc-model reads the layouts folder, starts any layout by name, checks the minimum release and updates the folder. Works with the current release too. M.
- [x] **4. Release without layouts.** codex-rum64-212. Packer, archive check, installer, release key and bc-serve's lookup. The archive check refuses a bundle with a layout or heat file; the fork's copy step (RUM70 step 4) uses the same function. M.
- [x] **5. CI and Gate E** check the production layouts against each release, and each layout change against the latest release. codex-rum64-212. M.
- [x] **6. First release without layouts**, merged by hand after step 3 is in the running image. Lead. It is also the first release whose bundle is copied to the public fork.

Step 6 must not come before step 3: today's bc-model needs layouts inside the release.

### State (28 December, checked on the installed release 2130.6.0)

Steps 1 and 3 to 6 are done: #3913 (releases without layouts), #3917 (checks), dashboard #93 and #95, and 2130.6.0, the first release without layouts. Step 2 was not: the serving tests still held a committed copy of every layout's values, so a changed value also changed a file under `engines/radiance`. #3894 and #3914 are in published release notes for that reason alone. And the engine build started for every change under `layouts/radiance`: #3927, #3929 and #3934 ran all of its stages.

Both are ended here:

- The serving tests read the layouts at run time with the component's own YAML reader. The copy, its generator and an unused list of layout hashes are deleted.
- `layouts/radiance` leaves the path lists of the engine build, except `graphs.json`. That file records which kernels each layout selects, and only built libraries can confirm it.
- The layout check now also builds and runs the serving tests that read layouts (`tools/bigcherry/release/layout_tests.py`). They need the engine's headers only, no kernel and no engine build. One test that reads layouts stays with the engine build, because it links the engine: the helper groups of the Flash-Next layouts in moe-remote.

Closed on 28 December with the installed release 2130.7.0 and the layouts of 5cf8c06d2:

- All five saved launches started. The launcher's store held no plan for any of them, so each measured once.
- Two further starts of `qwen27b-tp3-long-q8` both reported the stored plan as reused. The second start of the other four was not
  tried; the reuse does not depend on the layout.
- Gate E on 2130.6.0, the first release without layouts, carried the stored plans over for all six layouts and measured none.
- Gate E on 2130.7.0 passed for all six; its result names the release and the layouts commit.

The `kernels` lists leave the layouts under KSR05.

Known limit: `bc-serve explain` without `--native-config` does not compare the layout's kernel list with the installed libraries. The layout check therefore reads options, keys and values, not kernel choices.

## Detailed Solution & Technical Design

### The folder

```text
layouts/radiance/
  production/NAME.yaml
  test/NAME.yaml
  heat/                    # expert heat files the layouts name
  index.toml               # purpose and state of each layout (RSC50)
  graphs.json              # kernels each layout selects, recorded
```

It replaces engines/radiance/configs with its candidates folder, tools/lab/radiance/heat and tools/lab/radiance/layouts. The host has the same tree, so nothing is converted on the way.

### What belongs where

| Item | Side | Why |
|---|---|---|
| Layout files, index | layouts | the owner's choices |
| Expert heat files | layouts | measured for one model and arrangement |
| Recorded kernel choices (today shipped_graph_selections.json) | layouts | change with a layout; an engine change that alters them updates them in its own PR |
| The four values in calibration.yaml that match on the layout name flashnext-4gpu | layouts, inside that layout's file | they were measured on that arrangement |
| Other calibration.yaml values, archs.yaml, helper_profile.yaml | release | rules of the engine and facts about cards |
| Test presets and golden manifests of the serving tests | neither: the tests read the layouts | a committed copy would make a layout edit touch engine files |

The four values move into a new `x-bigcherry.calibration` list with the same keys, objective and evidence. They rank between the release's values and what the host has learned, as today.

### Heat files

The marker `@bundle/heat/NAME` becomes `@layouts/heat/NAME`. The lookup stays the same: a `heat` folder beside the folder that holds the layout. That works in the repository and on the host. The old marker is refused, with no alias.

### How an installed engine finds a layout

`--configs`, else `BIGCHERRY_CONFIGS`, as today. The step to the release's own copy is removed from start, serve, calibrate, explain, init and calibration-migrate. The image sets no `BIGCHERRY_CONFIGS`: repository tools there read it ahead of a worktree's layouts. `bc-model` searches the host folder itself and passes what bc-serve needs. Without a source, bc-serve stops and says so.

### Updating the folder

`bc-model layouts update` keeps the folder at `/etc/bigcherry/layouts`, which survives a container rebuild:

1. Fetch `layouts/radiance` of main into a new folder beside the current one.
2. Check it: every file is read, and the production layouts pass bc-serve's offline check with the installed release. Layouts that need a newer release are listed, not treated as errors.
3. Switch a link to the new folder. The previous one stays for `bc-model layouts back`.

It runs only when asked, from the command line or a button in the dashboard. A start never needs the network. A running model is not affected, because it runs from a sealed copy. `bc-model list` shows the folder's commit.

For work on a branch, `BC_LAYOUTS=<worktree>/layouts/radiance bc-model start NAME` uses that folder. This also gives test layouts a start by name with the lease, port and run folder handled, so no second start command is needed. A layout with an experimental library needs KSR11's test home and is refused by bc-model.

### Minimum release

```yaml
x-bigcherry:
  min-release: 2122.0.0     # optional; plain version, no digest
```

bc-serve compares it with the version in its release record and refuses an older one:

`layout qwen4-tp2-xtx-iq8r needs release 2122.0.0 or newer; this is 2121.2.0`

- A development build has no release version. It prints a note and goes on.
- Releases made before this item do not know the key. bc-model reads it first and gives the same message.
- It is stated only when an older release fails. CI finds this: a changed layout is checked with the latest release, and if it fails, the key must name a newer version. That version is the one shown in the open release PR.
- A production layout may not need an unpublished release. The engine change ships first.

### Nothing is measured again

From the code: a stored plan is found by model file, cards and the settings that decide memory. Neither the file's path, its name nor the release is part of that key. The live placement record is found by cards and model name. A changed file only makes the start write its record again, without measuring.

`min-release` and `calibration` must stay out of the plan key. `calibration` values change derived budgets, as they do today when calibration.yaml changes. A test starts from a stored plan made with the old file and expects it to be reused.

Saved launches hold a layout name. The host folder has production and test layouts, so a launch keeps working when its layout moves between them. Only a deleted layout ends it: #3632 removes qwen27b-tp3-q8, which the saved launch `qwen27b` uses. bc-model then says which layout is missing.

### No release from a layout change

- The release tool counts changes by folder. `layouts/` is outside `engines/radiance`, and is added to the excluded folders of bc-platform.
- The key that decides whether a release has a new runtime no longer contains layouts or heat files.
- The path lists that start an engine build contain nothing of `layouts/` but `graphs.json`.
- A commit that changes engine and layouts together counts for the engine only.

### Checks

| When | What |
|---|---|
| PR that changes a layout | Schema, RSC50's rules, and an offline check of the changed layouts with the latest published release. No engine build |
| PR that changes the engine | The production layouts of that commit are declared with the new build: every step has a GPU kernel, and changed kernel choices show in graphs.json |
| Release bundle | The same check with the packed bundle, before it is published |
| Gate E | Starts every production layout from main's folder with the installed release. Its result line names the release and the layouts commit |
| Production layout changed without a release | Gate E for the changed layouts, before the merge |

Gate E skips a run when nothing changed since the last pass. The layouts and heat files it starts become part of that comparison.

### Going back to an old release

Releases up to this change carry their own layouts, but the new bc-model does not read them. To go back that far, use the image of that time. For later releases, going back is `bc-model layouts back` where a layout needs the newer engine.

## Code Samples & Guidance

```text
find_layout(name):
    dirs = --configs or BIGCHERRY_CONFIGS
    fail "no layouts folder: set BIGCHERRY_CONFIGS or pass --configs" if none
    file = first dir/NAME.yaml, else fail listing the folders searched
    need = x-bigcherry.min-release;  have = version in the release record
    fail if need and have and have < need          # numeric, field by field
    note if need and not have

layouts update:
    new = fetch(main, "layouts/radiance")          # a folder named after the commit
    for f in new/production: bc-serve explain f    # offline, no card
    any failure other than min-release: keep the old folder, report
    ln -sfn new current                            # atomic by rename

calibration value for key K:
    learned on this host, else x-bigcherry.calibration, else the release's calibration.yaml
```

## Files

- layouts/radiance (new) from engines/radiance/configs, tools/lab/radiance/heat, tools/lab/radiance/layouts and tools/tests/release/fixtures/shipped_graph_selections.json
- engines/radiance/components/serving: main.cpp (lookup), config_loader.cpp (heat marker), xbigcherry.cpp and .h (two keys), serving.cpp (calibration order), release_archive.cpp and release_install.cpp (no layout members, none required), gen_fixture_presets.py, golden/
- engines/radiance/calibration.yaml: four entries leave
- tools/bigcherry/release: runtime_assets.py, runtime_inputs.py, ci_bundle.py
- tools/bigcherry/engine_adapters/radiance_layout.py, radiance_kernel_reach.py, tools/bigcherry/model_constants.py, cli/feature_report.py, and the lab scripts that name the old folder
- release-please-config.json, .github/workflows: pr-ci, radiance-build, radiance-release-bundle
- tools/lab/radiance/gate-e.sh, arm_yaml.py
- Dashboard repository: bc-model, its panel, the image's environment

## Validation

Smallest disproving test first: with the installed release and its stored plans, start flashnext-4gpu from a copied folder with the marker and the key changed. It must log that the stored plan is reused. If it measures again, stop and fix the key before moving anything.

1. Offline: each layout gives the same resolved settings, kernel choices and budgets before and after the move.
2. bc-serve: no source, unknown name, older, equal and newer release, development build, old marker.
3. A packed release has no layout and no heat file. The installer accepts it, and still accepts an installed older one.
4. A trial commit that changes only a layout: no release PR, no new runtime key, no engine build. One that changes the engine gives all three.
5. bc-model: every saved launch starts with its plan reused; a layout that needs a newer release is refused; a broken update leaves the old folder in use; a start works without a network.
6. Gate E on the first release without layouts.

Stop rules: a stored plan or placement record is not found; a layout resolves differently; a release contains a layout.

## Effort & Risk

Many small edits: about 60 code and test references to the old folder.

Risks:
- **Order.** A release without layouts and today's bc-model do not work together. Step 6 waits for the image.
- **Main is live.** A bad production layout on main reaches hosts at their next update. The checks before the merge and before the switch, and `layouts back`, limit that.
- **Two versions to report.** A result needs the release and the layouts commit. Gate E and the run record name both.
- #3632 and the RSC46 branches touch the old folder. The move comes after #3632, and open branches then move their files.

## Standards

- No fallback copy, alias or second lookup path
- No digest or build identity in a layout; plain versions only
- docs/reference/engines/radiance/SERVING_MANIFEST.md for the sealed copy
- Layout rules: RSC50. Test homes for experimental kernels: KSR11

## Acceptance Criteria

- A published release contains no layout and no heat file, and an engine without a layouts folder says what is missing.
- A merged layout change creates no release PR and no engine build, and reaches a host with one update command. Exception: a changed `graphs.json` (another kernel choice) runs one engine build, because only built libraries can confirm it.
- An installed engine that is too old refuses a layout by naming both versions.
- Every saved launch of this host whose layout still exists starts without measuring again.
- Each release's checks cover the full production set, and the results name release and layouts commit.

## Notes

2026-12-24 (AEDT): created on the owner's direction. It replaces RSC50's earlier plan that Gate E starts every layout in the release, and its separate start command.

2026-12-24, later: the public fork (RUM70) leaves the layouts out, so two conditions now depend on the old folder being there. `serving/CMakeLists.txt` builds the whole serving test suite only if `configs` exists, and `worker_slot_pool_test.cpp` skips its layout part without it. Step 1 has to change both paths in the same PR, and must show that these tests still ran. Otherwise they stop without notice.

### Dashboard image handoff, 24 December 2026

Agentbox owns the image and the copy of `bc-model` in the dashboard repository. The Dockerfile pins the release tag, archive and digest. Its update tool must keep the three in sync and obtain the matching published receipt. The installer needs the target SDK mounted. Run it in an installation root that survives a container restart. With the verified archive extracted in a private staging directory, use the following sequence.

```sh
"$stage/radiance_home/bin/bc-release" install --tag "$tag" --record "$receipt" --archive "$archive" --root "$root" --sdk "$sdk"
export BC_PREFIX="$root/releases/$tag"
"$BC_PREFIX/radiance_home/bin/bc-release" verify --root "$root" --sdk "$sdk"
bc-model layouts update
bc-model list --json
```

The installer creates `index.json`, stamps, and `releases/TAG/install.json`. If the image uses a `current` symlink it must set that link after verification. A plain extract in a top-level tag directory broke data discovery on the 2110.3.0 image.

Before enabling a release without layouts, confirm the new image runs with the existing release, the layouts snapshot survives restart, update refuses an invalid production layout without switching, and `bc-model layouts back` restores its predecessor. A saved launch and a test layout must resolve by name without network access. The same GPU lease covers either launch. Experimental plugins require a separate test home.

Offline proof with the 2121.3.0 candidate used a private installation root. Install and verify succeeded. All 21 production layouts from that candidate passed offline admission after moving them to the new folder structure and resolving heat files. Rechecking Flash-Next with the verified install returned `native admission preflight: PASS` with this command.

```sh
"$BC_PREFIX/radiance_home/bin/bc-serve" explain flashnext-4gpu --configs "$sealed" --native-config "$sealed/flashnext-4gpu.yaml" --model-root "$models"
```

Here `$sealed` contains the resolved copy for the installed version. This proves the release-side commands. The dashboard rebuild and live launch remain separate checks.

2026-12-24 (AEDT), priority raised: the public fork copies BigCherry's release bundles unchanged (owner), and no bundle with layouts may be published there. So the fork has no release page until step 6 is done. Order: steps 1 and 3 can run side by side, then 4, then 5's check of the packed bundle, then 6. The rest of step 5 may follow step 6.

## Change Log

- 2026-12-23T22:59:13.567095+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:46.801118+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T03:25:57.879584+00:00 (updated-by): Updated: section:notes
- 2026-12-24T03:26:17.303489+00:00 (updated-by): Updated: section:steps
- 2026-12-24T10:49:05.382749+00:00 (updated-by): Updated: priority='P0', section:notes
- 2026-12-28T02:18:12.576550+00:00 (state-transition): State: pending → completed
