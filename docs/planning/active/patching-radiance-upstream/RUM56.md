---
id: RUM56
order: 0
plan: patching-radiance-upstream
state: in_progress
created-at: '2026-12-19T10:59:15.365345+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Keep each patch self-contained: its settings, exceptions and tests declared in its own folder

## Description

**Later.** Set aside on 25 December 2026. Resume at an upstream bump, or when patches are reworked. A first slice exists as a diff, see the notes. Open, but nobody works on it now.

Archiving a patch should be moving its folder and removing its recipe line. Today it also means hand edits elsewhere. A first count on 2026-12-19 (patch ids mentioned outside the patch folders, comments included, so an upper bound): of 67 patches, 62 are referenced outside their folder and the recipes; 55 by tests, 25 by components, 20 by guard and inventory lists, 14 by other tools or config. 11 patches add flags that the serving contract also lists (rad0036, 0044, 0050, 0053, 0054, 0077, 0081, 0082, 0083, 0090, 0099). Separately, patches stack on each other and owned kernel libraries compile patched upstream source (the library part is RUM55).

## Steps

1. Classify each outside reference: a real code dependency, a list entry that could be declared by the patch, a test using a live patch as its example, or only a comment. Report counts per class.
2. Let a patch package declare its serving options, guard and naming exceptions and unit sharing; generate or merge the central lists from the packages and delete the hand-kept entries.
3. Change tests that use a live patch as an example to fixtures; keep a package's own tests in its folder.
4. Record the dependency chains between patches and which can be broken.

## Detailed Solution & Technical Design

### Design of 28 December: tests first (replaces the order of R1 to R7; for review)

Measured on origin/main 76ce16393, 71 live patches, `tools/tests` only:

| reference | refs | files |
|---|---|---|
| full name of a live patch | 151 | 59 (45 patches) |
| bare number of a live patch (comments, docstrings) | 102 | 37 |
| made-up fixture name (`rad0001_x`, `rad0099_demo`) | 92 | 10 |
| archived name | 24 | 9 |

Only the first row ties a test to a patch. 33 of the 59 files name one patch (20 of them are also named for it), 26 name several; 25 open a package folder and 28 assert an order, `requires` or set membership. Cost seen so far: the KSR13 archive commit changed 26 test lines naming a patch, the 2.13 bump 7.

**Slice 1: a patch's own tests live in its package.** `engines/radiance/patches/<id>/tests/test_*.py`, found relative to the file (`Path(__file__).parents[1]`), so no id in them. Archiving moves them; `archive/` is not collected. A tests folder changes no patch digest (`patch.py` and the validation files are what is hashed). Collection: `pytest.ini` `testpaths` gains `engines/radiance/patches` with `archive` in `norecursedirs`; the patch CI job and the workflow path filter get the same path; the `BC_WORK_ROOT` fallback of `tools/tests/conftest.py` moves to a root `conftest.py` if a moved test needs it. File names stay unique (pytest imports them by name). Then the single-patch files move, in a few mechanical PRs. Check: the collected test count and results are the same before and after each.

**Slice 2: the tests that name several patches.** Delete assertions that only restate `patch.toml` or `recipes.toml` (order, `requires`, membership, `chosen[-3:] == [...]`) and keep one test that reads every set and checks that each patch's `requires` come before it. A test of a tool or mechanism that borrows a live patch as its example gets a made-up fixture package.

**Slice 3: keep it so.** A hygiene test: no file under `tools/tests` contains a live patch's full name, except a short list with a reason a line (real tests across two packages). Bare numbers in prose are left alone.

**After that, the central lists** (the earlier R2 to R4): unit-sharing and naming exceptions from the packages. `serving.toml` stays central (it is the public contract of the serving settings), so the acceptance line becomes: archiving a patch with no dependents needs no hand edit of a test; its remaining edits are the recipes and the lists that still name it. Symbol dependency chains (R7) are not needed for this.

## Code Samples & Guidance

### Step 1 script (scratch; to be committed as `tools/bigcherry/patch/refs.py` in slice 1)

```python
"""Classify every mention of a live patch id outside its own folder."""
RX = re.compile(r"rad(\d{4})")
SKIP = ("engines/radiance/patches/archive/", "docs/", "releases/", "experiments/", ".github/")
LISTS = ("unit-sharing.toml", "naming-exceptions.toml", "model_constant_guard.toml",
         "serving-settings-inventory.toml", "recipes.toml")

def classify(path: str, line: str) -> str:
    s = line.strip()
    if path.endswith(".svg"): return "doc"
    if re.match(r"^(#|//|/?\*)", s): return "test" if is_test(path) else "comment"
    if is_message(path, line): return "message"
    if any(k in path for k in LISTS) or path.endswith((".toml", ".yaml", ".json")) and not is_test(path): return "list"
    if is_test(path): return "test"
    if path.endswith((".md", ".txt")): return "doc"
    return "code"

def scan(root: Path, live: dict[str, str]) -> dict[str, Counter]:
    out = defaultdict(Counter)
    for f in git_ls_files(root):
        if f.startswith(SKIP) or in_own_package(f, live): continue
        for line in read_lines(f):
            for n in set(RX.findall(line)):
                if n in live: out[live[n]][classify(f, line)] += 1
    return out
# CLI: bigcherry --engine radiance patch refs [--json] ; exits 0, report only
```

### Step 2: patch.toml declarations

```toml
# engines/radiance/patches/rad0081_kv_tier_verify/patch.toml (example)
[[declares.serving-option]]
flag = "--kv-tier-verify"
field = "/spec/processes/engine/tuning/kv_tier_verify"
type = "enum"
values = ["none", "sample", "all"]
doc = "What the engine checks of what the host KV tier gives back."

[[declares.naming-exception]]
name = "R4D_MOE_BLOCK_FP8_GEOMETRY_H"
reason = "predates the naming rule"

[[declares.unit-sharing]]
unit = "r4d_attn_paged_h256_gqa6"
reason = "edits are to disjoint regions of the unit"

[[declares.constant-allow]]
file = "patch.py"                     # relative to the package; generator writes the full path
anchor = "X(B16I8,  4, \"bf16_i8\",  49, 32,  0, 48, 32)"
category = "A"
reason = "Packed KV descriptor row widths are the ABI44 format contract."
```

```python
# tools/bigcherry/patch/declared.py
KINDS = {
    "naming-exception": ("engines/radiance/patches/naming-exceptions.toml", _naming_rows),
    "unit-sharing":     ("engines/radiance/patches/unit-sharing.toml", _sharing_rows),
    "constant-allow":   ("engines/radiance/model_constant_guard.toml", _allow_rows),
    "serving-option":   ("engines/radiance/components/serving/contract/serving.toml", _serving_rows),
}

def generate(engine: str, *, check: bool) -> list[str]:
    reg = registry.load_registry(engine, patches_root(engine))
    changed = []
    for kind, (target, rows) in KINDS.items():
        manual = read_manual_section(target)            # entries whose layer/path is not a patch
        declared = [rows(d.patch_id, e) for d in reg.live() for e in d.declares.get(kind, ())]
        text = render(target, manual, sorted(declared))
        if read(target) != text:
            changed.append(target)
            if not check: write(target, text)
    return changed
```

unit-sharing is mostly derivable: `layers` = every live package whose `units` lists the unit, plus rewrite layers from components. Only the `reason` needs declaring, so `[[declares.unit-sharing]]` carries the reason and the generator computes `layers` from `units` (removes 13 ids of hand-maintained lists).

serving.toml: the generator writes the patch-owned fields into a marked block; schema JSON, serving-fields.md and the settings inventory are already produced from serving.toml by the existing contract generator, so they follow.

### Step 3: fixture packages

```
tools/tests/fixtures/patches/
  fx0001_anchor_basic/{patch.toml,patch.py}        # replaces tests that use rad0002 as an anchor example
  fx0002_shared_unit_a/ fx0003_shared_unit_b/      # unit-sharing and gate-1 overlap tests
  fx0004_created_file/                             # create=True and naming-rule tests
```

```python
# tools/tests/patch/conftest.py
@pytest.fixture
def fixture_patches(monkeypatch):
    root = Path(__file__).parents[1] / "fixtures/patches"
    monkeypatch.setenv("BC_PATCHES_ROOT", str(root))   # ProjectContext.patches_root honours it (one new line there)
    return root
```

Per-patch behaviour tests move to `engines/radiance/patches/<id>/tests/test_*.py`; `pyproject` testpaths add `engines/radiance/patches/*/tests`. Archival already moves `tests/` with the package.

### Step 4: dependency chains from the composed tree

```python
def symbol_deps(engine: str) -> dict[str, set[str]]:
    tree = materialize_tree(engine, production_ids(engine, "radiance"), scratch)
    created = {sym: pid for pid, syms in symbols_created_by(tree, patches) for sym in syms}  # extern "C" names, flags
    deps = defaultdict(set)
    for comp in components(engine):
        for sym in referenced_symbols(comp):            # nm -u on the built .so, or a grep of extern decls
            if sym in created: deps[comp].add(created[sym])
    return deps   # written to patch.toml `required-by` by the generator, checked for drift
```

## Files



## Validation

Archive one patch with serving flags in a throwaway branch: only its folder and recipe line change, and patch-lint, patch tests, release and core tests and composition pass. Composed source and the serving contract are identical before and after each migration step.

Step 1 result reproduced by the scratch classifier on 4dc5dcfc2: 64 of 65 live patches referenced outside their folder; 63 via lists (30 outside recipes.toml), 55 via 363 test lines in 79 files, 48 via comments, 3 via message strings, 0 code branches on ids.

## Effort & Risk



## Standards



## Acceptance Criteria

Archiving a patch with no dependents needs no hand edit outside its folder and the recipes; the classified counts are reported before and after.

## Notes

2026-12-19 owner-approved. Does not hold the bump (RUM53). Start with step 1; it decides how large steps 2 and 3 are.

2026-12-19: step 1 done (counts in the solution); recipes.toml stays the composition authority. Steps 2 and 3 designed with code; no owner decision needed unless the generated files should also stop being committed (proposed: keep them committed, regenerate-and-diff check informational).

2026-12-19 owner-approved: every patch summary opens with three plain lines: what it does, who uses it, and when it can be removed. No plan codes in those lines. Include this in the package declaration work.

## Slices (2026-12-19)

1. **R1, `patch refs` report** (basic): commit the classifier as `bigcherry patch refs`, report-only, with a unit test on a two-package fixture. Accept: the counts above reproduce; no merge gate.
2. **R2, unit-sharing generated from `units`** (intermediate): `[[declares.unit-sharing]]` reason + generator; move the 13 ids into their packages. Accept: regenerated unit-sharing.toml is semantically equal to today's (same unit to layer sets), unit_ownership tests pass.
3. **R3, naming exceptions and constant allows declared** (basic): 9 + 5 ids. Accept: patch-lint and model_constants tests pass with generated files.
4. **R4, serving options declared** (advanced): 13 ids into `[[declares.serving-option]]`; generator writes the patch block of serving.toml, existing contract generator does the rest. Accept: generated serving.toml, schema JSON and serving-fields.md identical to today's; serving tests pass.
5. **R5, fixtures** (intermediate): fixture packages + conftest; migrate mechanism tests one directory at a time. Accept: test count unchanged, `patch refs` test class drops toward per-package tests only.
6. **R6, per-package tests move into packages** (basic, mechanical, can split by range of ids).
7. **R7, symbol dependency chains** (advanced): composed-tree symbol scan; writes `required-by`. Accept: finds rad0012 and rad0046 consumers, the 11 serving-flag patches.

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

Each patch.toml gets optional sections. A generator (`bigcherry patch gen-lists`) writes the central files from them; the central files keep only non-patch entries (component rewrites, tools). Checkers read the generated files as today, so no consumer changes. The generated files carry a header line `# generated from patch.toml [declares] sections; edit the package`; the CI check is "regenerate and diff", informational files are not merge gates (owner rule), only the inputs to patch-lint are.

## Step 3 design: tests to fixtures

Tests that use a live patch as an *example* of a mechanism (anchor, guard, compose, naming) switch to fixture packages under `tools/tests/fixtures/patches/fx00NN_*` with the same layout, loaded by setting the patches root. Tests that test a patch's own behaviour move into that package's `tests/` folder (the archive precedent already does this) and are collected from `engines/radiance/patches/*/tests`. After both, a patch id outside its folder means a real dependency.

2026-12-27: slice R1 was written on the 2.12 bump branch and not merged. It is kept as [a diff](../../../evidence/2026-12-27-unmerged-branches/patch-refs.diff).

## Change Log

- 2026-12-19T10:59:15.365345+00:00 (created-by): Created by agent
- 2026-12-19T10:59:28.929873+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T11:25:39.310303+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-19T11:46:12.519584+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:30:55.804145+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.982862+00:00 (state-transition): State: deferred → pending
- 2026-12-28T06:54:52.805489+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T06:54:52.918464+00:00 (state-transition): State: pending → in_progress
