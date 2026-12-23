---
id: RUM70
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-23T04:52:03.102805+00:00'
breadth: ''
skill: intermediate
created-by: claude
work: M
priority: P1
---

# Publish the complete BC Radiance source into the engine fork after each pin bump (generated branch)

## Description

Owner request, 2026-12-23. BigCherry keeps working as it does now: the patches and components here are the only source of BC Radiance. After each pin bump a tool publishes the result into the public fork `bigcherry-radiance`, so that people can read it, clone it and compare it with upstream as ordinary Git history.

| In the fork | Content | Changed by |
|---|---|---|
| `main` | the unmodified upstream release, no commit of ours | the tool, fast-forward only |
| tags `v*` | upstream's own tags | the tool, copied as they are |
| `bc/<tag>` (first: `bc/v2.12.1`) | the upstream tag, one commit per patch, then one commit with everything of ours | the tool, created once |

Nobody edits the fork by hand. A change goes into BigCherry and appears in the next publication.

The branch is the full product source, not only the engine (owner, 2026-12-23):

| Part | In the branch |
|---|---|
| Patched engine | the upstream tree with every production patch |
| Kernel libraries | `libr3d-bc`, `libr4d-bc`, `libr2d-bc`, `libr2d`, `libr3d`, `libgeneric-gfx11`, and what they share: `kernel-shared`, the shim headers, the rewrite script |
| Helper cards | `moe-remote`: `libr3moe` and the worker |
| Serving | `serving` (`bc-serve`, `bc-release`), `scheduling`, `kv-cache`, `recorder` |
| Data | the shipped configs, card and calibration files, the expert lists the configs name |
| Build | one script that builds all of it, without BigCherry |

The branch must build from its first publication. A published branch is never changed, so `bc/v2.12.1` without a build could never get one. The extra work is small: every part already configures from a clone of the fork (see Validation).

Repositories, remotes and access: `docs/reference/build/ENGINE_FORK.md`.

## Steps

1. `[fork]` in `engine.toml`, its loader, and the test that every build input is published.
2. Generator: `engine-fork publish --dry-run`, which makes the commits in a local clone and runs every check, without a push.
3. Build script and check E: build a clean clone in the CI image.
4. Push part: `sync` and `publish`, with a test against local bare repositories.
5. `pin-release` phase `fork`, after `release`.
6. First publication: `bc/v2.12.1`, from the BigCherry release that contains the 2.12.1 bump. Dry run first; bigcherry-3 reads the generated branch before the push.

Steps 1 to 4 are one PR, step 5 a second one. BigCherry's own build does not change, so no card is needed.

## Detailed Solution & Technical Design

### Commands

```
bigcherry --engine radiance engine-fork sync    --tag v2.12.1 [--dry-run]
bigcherry --engine radiance engine-fork publish --release bc-radiance-<version> [--dry-run]
bigcherry --engine radiance engine-fork status
```

`publish` runs `sync` first. `status` prints, for each remote, the commit of `main`, of the upstream tag and of the `bc/` branch.

### Input is a BigCherry release tag

`publish` reads the patches and components from a release tag, in a temporary worktree. A release exists only after pin-bump passed and the bump was merged. An unmerged bump branch can still change in review, and a published branch cannot, because nothing is ever forced. The same release always gives the same commit ids: names and dates are fixed, and the date is that of the release commit.

`pin-release` calls it in a new phase `fork`, after `release`. A failure there (host down, no access) is printed with the command to repeat and does not stop the release.

### Settings

```toml
[fork]                                   # engines/radiance/engine.toml
remotes = ["origin", "codeberg"]         # push order; names of remotes in the fork's clone
branch  = "bc/{tag}"
source  = "radiance"                     # the recipe source that is published
prefix  = "bigcherry"                    # where our own files go in the fork
own     = ["engines/radiance/components", "engines/radiance/shim", "engines/radiance/rewrite",
           "engines/radiance/configs", "engines/radiance/archs.yaml", "engines/radiance/calibration.yaml",
           "engines/radiance/helper_profile.yaml",
           "tools/lab/radiance/heat",                 # expert lists the configs name
           "docs/design/serving-manifest-v2",         # read by the serving and moe-remote tests
           "tools/tests/fixtures/calibration"]        # read by the serving tests
```

The clone is `<work-root>/engine-fork/radiance`: full history, used by this tool only, set up as ENGINE_FORK.md says. The campaign mirror is not used, because it can be shallow and builds read it. No address, account or path is in the code.

Our files keep their BigCherry path below `bigcherry/`, for example `bigcherry/engines/radiance/components/libr3d-bc`. The components find each other by relative path (`../../shim`), so they build there without a change.

### Sync

```
sync(tag):
    lock the clone; refuse if it has local changes
    fetch upstream with tags
    want = commit of tag                          # refuse if upstream has no such tag
    for r in remotes, in order:
        have = main on r
        if want is an ancestor of have: main is already there or newer, leave it
        elif have is an ancestor of want: push want to r main       # plain push
        else: refuse: main on r has commits upstream does not have
        if r lacks the tag: push the tag
        elif its tag object differs from upstream's: refuse
```

### Publish

```
publish(release):
    in = temporary worktree of BigCherry at the release tag
    pin, tag = pinned commit and pinned-version from in
    refuse if the upstream tag does not point at pin
    sync(tag)

    plan = the build's own source plan for `source`, project_root = in
    refuse if the engine has an overlay enabled             # not used by radiance
    check out pin, detached
    for p in plan.patches:                                  # the order the build applies them
        apply p with the build's own apply function, digest checked
        git add -f exactly the files p names
        refuse if nothing changed
        commit: title    the patch id
                body     the text of its SUMMARY.md
                trailers Patch-Id, Patch-Digest, BigCherry-Release
    check A
    add `own` from the release commit below prefix/, plus the generated README.md, build.sh and publication.json
    commit "BigCherry libraries, components and build"
    checks B, C, D, E

    name = branch for tag
    for r in remotes, in order:
        have = name on r
        if have is absent: push the commit to r name        # plain push
        elif have is our commit: already published
        else: refuse and print both commits
    read back main, tag and branch from every remote and compare
```

The order is the build's, not the list in `recipes.toml`. The two differ, because the build sorts by the `requires` entries.

### Checks, all before the first push

- **A. Patched engine.** The tree after the last patch commit is the source tree the release was built from. Compare with a fresh `materialize_source` of the same plan and with the source tree in the build's record, if the release has one.
- **B. Own files.** For each `own` path the Git tree id in the fork equals the one in the release commit.
- **C. Nothing else.** `git diff <last patch commit>..<head>` touches only `bigcherry/`, and `LICENSE` and `NOTICE` are upstream's.
- **D. Nothing private.** The forbidden-terms scan of added lines, commit messages and the branch name finds nothing. Upstream's own lines are not scanned.
- **E. It builds.** A clean clone of the branch builds in the CI image with no BigCherry checkout present. Every library and program of the release bundle exists, and the kernel code of each library is that of the release (`kernel_code_compare`).

`publication.json` holds the release, its commit, the upstream tag and commit, the patched tree id and the ordered patches with digests. The README says that the branch is generated, that these files changed from upstream (Apache 2.0, section 4b), where to send changes, and how to build.

### Build script

`bigcherry/build.sh` is generated from `engine.toml` and the `component.toml` files, so there is no second list to keep. It does what `runtime_bundle.build_runtime` does:

```
build.sh --rocm DIR --out DIR [--targets gfx1201]
    engine:  cmake -S <clone> with the rocm-paths, and each repo-paths value below bigcherry/ ; build all
             install into <out>/prefix
    helpers: build r3_moe_worker and libr3moe in the engine's build tree
    each other component, in build order:
             cmake -S bigcherry/engines/radiance/components/<name>
                   -D RADIANCE_SRC=<clone> -D CMAKE_PREFIX_PATH=<out>/prefix  and its own configure values
             build ; copy its declared outputs into <out>/radiance_home
    copy data files, configs and expert lists into the place the release bundle uses
```

### What does not go in

| Left out | Why | Effect in the fork |
|---|---|---|
| Kernel library tests (`libr3d_bc_built_plugin_tests` and the same for `libr4d-bc`, `libr2d-bc`) | Python tests that use much of BigCherry's `tools/` | the libraries build; these tests run in BigCherry only |
| Diagnostic and experimental patches, for example the engine side of the recorder (`rad0085`) | not in the production source, so not in the product | the `recorder` source is there, but the engine is not connected to it, as in our release |
| Release packing, `accept`, benchmarks, lab tools, patch evidence, plans | BigCherry platform, not product | the script gives a runnable folder, not a signed release bundle |
| ROCm, GCC, Ninja, Python | external | listed with versions in the README |
| Model files | not source | none |

### A second release on the same upstream tag

We often release new patches without a new upstream tag. `bc/<tag>` is then already taken and is not changed. Default: publish pin bumps only. If a later release should also be published, `--revision 2` makes `bc/<tag>-r2`. The tool never picks a new name by itself. The owner has been asked whether every release should be published instead.

### Failures

| Case | Result |
|---|---|
| GitHub done, Codeberg fails | exit 1. Run again: same commit ids, GitHub says already published, Codeberg gets the same commit |
| Someone pushed to `main` or `bc/<tag>` by hand | refused, nothing overwritten; a person decides |
| A check fails | nothing is pushed, on any remote |
| The tool changed and gives other commits for a published release | refused, as above |
| No access key for a remote in this environment | that remote fails, with the command to run where the key is |

## Code Samples & Guidance



## Files

- `engines/radiance/engine.toml`: `[fork]`
- `tools/bigcherry/core/engines.py`: load `[fork]`
- `tools/bigcherry/release/engine_fork.py`: new, sync, publish, status
- `tools/bigcherry/release/engine_fork_build.py`: new, writes `build.sh`
- `tools/bigcherry/cli/main.py`, `tools/bigcherry/cli/engine_scope.py`: the command
- `tools/bigcherry/release/pin_release.py`: phase `fork`
- `tools/tests/release/test_engine_fork.py`: new
- `docs/reference/build/ENGINE_FORK.md`, `docs/reference/build/PIN_BUMP.md`, `docs/reference/build/RELEASES.md`

## Validation

Tried 2026-12-23 in a scratch clone of the fork, with no push and no card:

- 50 production patches of main applied one at a time on v2.12.0: 50 commits, none empty.
- With the 49 patches of an existing build, the last tree is `be14b81eba504ff288ad87ac33232bb0ede199e8`. That is the source tree id in that build's record.
- Two runs gave the same commit ids.
- `components`, `shim`, `rewrite` and `configs` have the same tree ids in the fork as in BigCherry.
- From that clone alone, the engine and all seven separately built components configure without error, and no generated build file names a path in a BigCherry checkout. For the components, the installed engine package came from an existing build. **Nothing was compiled**, so check E is still open.
- The fork's `main` on GitHub is at v2.12.1, with no commit of ours. The Codeberg side was not checked.

Tests to write, with small local repositories:

- first publication; second run does nothing; one remote behind is caught up
- `main` with a foreign commit, a different tag object, and a taken branch are each refused, and no remote changes
- one changed byte in a patched file or an own file fails check A or B
- a private path in a component fails check D
- every `[components]` directory and every `repo-inputs` file is covered by `own`
- no push command contains `--force`, `+` or a delete

## Effort & Risk

Medium. The existing build code already does the hard part, applying the patches and naming the tree. The risk is in publishing something wrong that cannot be taken back, so every check runs before the first push and the first run is a reviewed dry run.

## Standards



## Acceptance Criteria

- `bc/v2.12.1` is on GitHub and Codeberg with the same commit id, made by the tool from a BigCherry release.
- Its tree before the last commit is the source tree of that release's build, and its own files are those of the release.
- A clean clone builds the engine, all our libraries, the helper worker and `bc-serve` with one command, and the kernel code is that of the release.
- `main` on both is upstream's v2.12.1 with no commit of ours.
- A second run changes nothing.
- The next pin bump publishes through `pin-release`, without extra steps by hand.

## Notes

- Owner (lead, 2026-12-23): codex-rum64-212, after RUM69 is merged. It is doing the 2.12.1 bump and knows pin-bump, and the first publication needs that release. bigcherry-3 reviews.
- The Codeberg push needs the deploy key. The first real run has to happen where that key is.
- Links from component documents to other BigCherry documents do not work in the fork. The README there links to BigCherry instead.

## Change Log

- 2026-12-23T04:52:03.102805+00:00 (created-by): Created by claude
- 2026-12-23T04:52:47.656185+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
