---
id: RUM56
order: 3
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-19T10:59:15.365345+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P0
---

# Keep each patch self-contained: its settings, exceptions and tests declared in its own folder

## Description

Archiving a patch should be moving its folder and removing its recipe line. Today it also means hand edits elsewhere, above all in tests that name patch ids.

## Steps

1. [x] Collection and lookup: one shared lookup of a patch's tests (central folder and `<package>/tests`), package tests run with pytest; root conftest; shared test helpers in `tools/tests/support`; CI paths (#3986).
2. [x] Move the single-patch tests into their packages (#3990, 17 files).
3. [x] Tests naming a patch and its `requires`: moved into that patch's package (#3994, 20 files); the one positional assert became an order check.
4. [x] Hygiene check (#3996): a central test names no live patch unless listed with a reason; a package test names only its patch and its `requires`.
5. [x] Unit-sharing and naming exceptions: not moved into the packages. An entry naming an archived patch is no longer a stale-entry failure, which meets the same aim without changing any manifest.

## Detailed Solution & Technical Design

### Design of 28 December: tests first (reviewed by bigcherry-3: GO with the points below; replaces R1 to R7)

Measured on origin/main 76ce16393, 71 live patches, `tools/tests` only:

| reference | refs | files |
|---|---|---|
| full name of a live patch | 151 | 59 (45 patches) |
| bare number of a live patch (comments, docstrings) | 102 | 37 |
| made-up fixture name (`rad0001_x`, `rad0099_demo`) | 92 | 10 |
| archived name | 24 | 9 |

Only the first row ties a test to a patch. 33 of the 59 files name one patch, 26 name several. Cost seen so far: the KSR13 archive commit changed 26 test lines naming a patch, the 2.13 bump 7.

**Slice 1: a patch's own tests live in its package**, `engines/radiance/patches/<id>/tests/test_*.py`, found relative to the file. Archiving moves them; `archive/` is not collected; no patch digest changes. Before any file moves:
- One shared lookup for the two release tools that find tests by path (`release/pin_bump.py`, `release/patch_promote.py`), central folder plus `<package>/tests`, package tests run with pytest (unittest does not run plain `def test_` functions). Test: a fixture package's failing test fails the bump check.
- Shared helpers (`_vtp_promotion_support`, and what is imported from `test_vtp14_n1_rank_code_selection` and `test_glm03_kvfirst`) move to an importable module. A moved file must also pass when run alone.
- `tools/tests/conftest.py` moves whole to a root `conftest.py` (sys.path, exec temp folder, environment restore); no second copy.
- `pytest.ini`, the patch CI job and its path filter include the packages. File names stay unique.

Then the single-patch files move in a few mechanical PRs; passed and skipped counts are compared separately with `RADIANCE_SRC` set. The three single-patch files in `tools/tests/radiance` then run in the patch job only.

**Slice 2: tests naming several patches.** Delete assertions that only restate `patch.toml` or `recipes.toml`; where an edit needs another patch's text and `requires` does not say so, add the `requires` first; one test reads every set and checks the `requires` order. A borrowed example becomes a made-up fixture package under `tools/tests/fixtures` (never under `patches/`, where the registry would find it).

**Slice 3: keep it so.** A hygiene test over `tools/tests` and the package tests: a central file names no live patch's full name, except a short list with a reason a line; a package's test names only its own patch and those in its `requires`. Bare numbers in prose are left alone.

**After that:** unit-sharing and naming exceptions from the packages. `serving.toml` stays central. No `patch refs` command unless slice 3 needs it; symbol dependency chains are not needed.

## Code Samples & Guidance

Removed 28 December: the earlier sketches (generated lists, `patch refs`) are replaced by the design above.

## Files



## Validation

- Host suites pass after each slice.
- Trial on 28 December, each in turn: `rad0137_helper_code_preload`, `rad0099_allow_mixed_arch` and `rad0036_prefill_governor` moved to `archive/` with their recipe mentions removed and nothing else edited. The patch, release, hygiene and package tests passed each time (2577 to 2580 passed, 99 skipped, 0 failed).
- Left for a hand edit: the 14 central test files on the hygiene list, when one of the patches they read is archived; `serving.toml` and `model_constant_guard.toml` where they name the patch.

## Effort & Risk



## Standards



## Acceptance Criteria

Archiving a patch with no dependents needs no hand edit of a test; its remaining edits are the recipes and the lists that still name it.

## Notes

2026-12-19 owner-approved. Does not hold the bump (RUM53). Start with step 1; it decides how large steps 2 and 3 are.

2026-12-19: step 1 done (counts in the solution); recipes.toml stays the composition authority. Steps 2 and 3 designed with code; no owner decision needed unless the generated files should also stop being committed (proposed: keep them committed, regenerate-and-diff check informational).

2026-12-19 owner-approved: every patch summary opens with three plain lines: what it does, who uses it, and when it can be removed. No plan codes in those lines. Include this in the package declaration work.

## Slices (2026-12-19)

Replaced by the design of 28 December.

## Step 1 done (2026-12-19): classification of every reference outside a patch's folder

Scope: tracked files on origin/main 4dc5dcfc2, excluding patch folders, `patches/archive/`, `docs/`, `releases/`, `experiments/` and `.github/`. 65 live patch ids, 64 referenced. References are counted per line, by class:

| class | refs | patches | what it is |
|---|---|---|---|
| list entry | 181 | 63 | recipes.toml 62 ids (the composition authority; stays central) and seven lists a package could declare: unit-sharing.toml 13 ids, serving.toml 13, naming-exceptions.toml 9, model_constant_guard.toml 5, serving-settings-inventory.toml 1, moe-remote component.toml 2, lab helper-ab.json 1 |
| test using a live patch | 363 | 55 | 79 test files; 83 distinct `radNNNN_name` ids named in tools/tests |
| comment | 170 | 48 | config YAML comments (rad0022/0032/0033/0038/0082/0083...), component source comments |
| message string | 21 | 3 | rad0011 (16: serving plan producer string `radiance --plan-memory (rad0011)`, its comments), rad0055, rad0101 |
| code dependency by id | 0 | 0 | no code branches on a patch id |

Without recipes.toml, **30 distinct patches** appear in lists a package could own. Code dependencies by *symbol* (a component calling a function a patch creates, e.g. `bc_r4d_configure_helper` from rad0012, `r4d_rad_had_quant_act_fp8` from rad0046, the 11 serving flags) are not visible by id grep; that is step 4 (dependency chains), computed from the composed tree instead (code below).

The two text forms that are contracts, not prose: serving.toml's `const = "radiance --plan-memory (rad0011)"` (a wire value checked by bc-serve) and the model_constant_guard `path = engines/radiance/patches/<id>/...` allow entries. Both move to package declarations in step 2; the rad0011 wire string stays a literal (it is a protocol value) but its owner becomes the package.

## Step 2 design: the package declares, generators assemble

Replaced by the design of 28 December.

## Step 3 design: tests to fixtures

Replaced by the design of 28 December.

## Change Log

- 2026-12-19T10:59:15.365345+00:00 (created-by): Created by agent
- 2026-12-19T10:59:28.929873+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T11:25:39.310303+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-19T11:46:12.519584+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:30:55.804145+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.982862+00:00 (state-transition): State: deferred → pending
- 2026-12-28T06:54:52.805489+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T06:54:52.918464+00:00 (state-transition): State: pending → in_progress
- 2026-12-28T06:56:06.156676+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:acceptance_criteria, section:slices_2026_12_19, section:step_2_design_the_package_declares_generators_assemble, section:step_3_design_tests_to_fixtures
- 2026-12-28T07:04:10.359934+00:00 (updated-by): Updated: section:steps
- 2026-12-28T07:54:37.281094+00:00 (updated-by): Updated: section:steps
- 2026-12-28T08:20:31.033543+00:00 (updated-by): Updated: section:steps
- 2026-12-28T09:16:22.619845+00:00 (updated-by): Updated: section:steps
- 2026-12-28T11:14:29.283603+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-28T11:14:29.384278+00:00 (state-transition): State: in_progress → completed
- 2026-12-28T11:53:46.823411+00:00 (updated-by): Updated: order=3, priority='P0'
