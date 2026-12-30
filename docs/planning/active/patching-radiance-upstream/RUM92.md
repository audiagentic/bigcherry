---
id: RUM92
order: 17
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-30T03:44:10.524034+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P2
---

# One build path: the release is built from the public fork source with the script users get

## Description

Approved by the owner on 30 December 2026: plan now, implement later.

Today the same engine is built in two ways:

| | Our release | Public fork |
|---|---|---|
| Source | pinned upstream, patches applied in a source folder, components read from this repository | one generated tree, `engine-fork generate` |
| Build | `bigcherry build`, about 40 Python files | `bigcherry/build.sh` |
| Tested | component tests, gates, cards | nothing; compiling was turned off on 30 December because it took up to 90 minutes a card family without a compiler cache |

So users get a script that nobody checks, and two lists of build steps have to be kept equal.

**In short.** The generated tree becomes the only source of a build, and `build.sh` the only way to compile it. Our tests, gates, receipt and packing stay, but around that build and not inside it. The tree that was built and tested is the one that gets published. The separate fork build goes away.

## Steps

Start after the build-time work of codex-eng22 has merged, because both change the same workflow.

1. [ ] **Compare the two builds once** (no cards). Same commit, same image, gfx1201, build path `/src`. List every file of the bundle that differs, and why. Kernel code was equal on 28 December; the host programs were never compared. Every difference is removed or explained in this item before step 3.
2. [ ] **`build.sh` learns what our build needs**, all of it useful to users too: a compiler cache, building one part at a time, building the tests. See "The script". Its output without options stays the same.
3. [ ] **Pull requests and main build from the generated tree.** The old build runs beside it once, on that pull request, and the two bundles are compared again. Then it is switched off. Must not be slower than the old one, cold and warm.
4. [ ] **Releases.** The bundle comes from the same job. The publisher pushes the tree the receipt names and refuses any other. An unchanged tree reuses the earlier bundle.
5. [ ] **Builds on the lab host.** `bigcherry build` generates the tree, from uncommitted work too, and calls `build.sh`. Diagnostic builds and experiments use the same way with their own patch list.
6. [ ] **Remove the old way:** `radiance-fork-build.yml`, the compile and component steps in `campaign/`, the hand-kept list of build inputs, and the text about two builds.

Each step is one pull request. Steps 1 and 2 change nothing in what is released.

## Detailed Solution & Technical Design

### The order in CI

```text
commit
  -> generate the tree            1 to 2 min; name, term and patch checks as today
  -> build.sh --targets gfx1201   in the build image, no network, only the tree mounted
  -> component tests, composition gates, kernel lists
  -> pack, restore, layout check, receipt (names the tree)
  -> release: attach the bundle, then publish exactly that tree
```

A pull request stops before "attach". A merge to main also publishes the tree to `bc/vX.Y.Z`, and only after this build passed. That gives back the promise that the branch builds, without a second compile.

### What identifies a build

The id of the generated tree, less Markdown and `publication.json`. It covers the patched engine, our components, the settings and the script itself. Two things follow:

- The reuse key becomes tree id, build image, payload rule and ROCm version. `BUILD_INPUTS` (about 40 paths) and most of `runtime_inputs.py` are no longer needed. A change to our Python tools then no longer forces a rebuild of the same bytes.
- `publication.json` names the bundle and its checksum, so it can only be written after the build. That is why it is not part of the id. The build gets a tree without it.

The receipt gains `tree`. The old field for the patched engine source stays, so older checks keep working.

### The script

| Needed | Form | Default for users |
|---|---|---|
| Compiler cache | the CMake launcher variables for C, C++ and HIP, passed on when set | off |
| One part at a time, for parallel runners | `--only NAME[,NAME]`, where `engine` is one of the names | everything |
| Several parts at once on one machine | components side by side under one job limit, as our driver does | on, if ninja supports it |
| Card-free tests | `--tests` builds the test programs the components declare | off |
| Install files for a part without the engine | headers and package files only | used by `--only` |

The script stays generated from `engine.toml` and the `component.toml` files. It stays shell only, with no Python and nothing of ours outside the tree. Parts and their order are printed by `--list`, so the workflow has no list of its own.

### What stays outside the script

- Component test runs and the checks that need this repository: composition gates, feature keys, kernel lists, host scheduler cases, layout check.
- Test files the tree leaves out on purpose (layout snapshots, heat records, a release archive). They are laid over a **copy** of the tree after the shipped files have been staged and hashed. The tests then cannot change what is released.
- Experimental kernel libraries. They are not in the tree and not in a release. They compile against the installed headers of the finished build, in a job of their own, so a pull request still shows when one breaks.
- Build metadata, receipt, packing and restore check.

### Compiler cache

The cache holds paths. Source and output are always mounted at `/src` and `/out`, in CI and on the lab host, so that a cache entry made by one is found by the other. The first build after the switch is cold: plan it for a quiet hour and expect about 30 minutes with parallel runners.

### Other card families

Releases hold gfx1201, gfx1100 and gfx1030. The script can also build upstream's kernels for other cards, and by default builds all of them. One run with all targets is made at each upstream bump and when the target list changes, with the cache. It is the same workflow with a longer target list, not a second build path.

### Not part of this item

- An image for users ([RUM72](RUM72.md)). It becomes simpler, since the root script can call the same `build.sh`.
- Copying our binaries to the fork's release pages.
- Any change to what a release contains.

## Code Samples & Guidance

```sh
# users
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build --targets gfx1201

# CI, one runner of a cold build
CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_HIP_COMPILER_LAUNCHER=ccache \
  bigcherry/build.sh --rocm "$ROCM_PATH" --out /out --targets gfx1201 --only libr3d-bc

# CI, the build that is tested and packed
bigcherry/build.sh --rocm "$ROCM_PATH" --out /out --targets gfx1201 --tests
```

```text
publish(release):
    receipt = bundle receipt of this release
    tree    = generate(release commit)
    refuse unless id(tree without pages and publication.json) == receipt.tree
    write publication.json (bundle name, checksum), commit, tag, push
```

## Files

- `tools/bigcherry/release/engine_fork_build.py` (the script), `engine_fork.py` (tree from uncommitted work, id), `engine_fork_follow.py`, `ci_bundle.py`, `runtime_inputs.py`, `runtime_assets.py`
- `tools/bigcherry/campaign/build.py`, `runtime_bundle.py`, `component_scheduler.py`, `lane.py`: compile steps move into the script or go
- `.github/workflows/radiance-build.yml`, `radiance-release-bundle.yml`, `radiance-fork-publish.yml`, `radiance-fork-follow.yml`; `radiance-fork-build.yml` is removed
- `docs/reference/build/BUILD.md`, `ENGINE_FORK.md`, `COMPONENT_BUILD.md`, `RELEASES.md`

## Validation

Card-free:

1. Old and new bundle of one commit: the same file list, equal kernel code in every library, and host programs equal or each difference explained.
2. A tree with a missing file, a component whose output is missing, and an unknown part name each stop the build with a clear message.
3. A change of a test file, a page or a Python tool gives the same build id. A change of a patch, a component source, `engine.toml` or the script gives another.
4. The publisher refuses a tree that differs from the receipt by one byte.
5. `build.sh` run in a clean image with only the published tree gives the same kernel code as the release.
6. Time of a warm and a cold build in CI, three runs each, against the old way.

On cards: nothing extra. If step 1 shows equal kernels, Gate E of the first release built this way is the check. If a host program differs, one start of `flashnext-4gpu` before that release.

## Effort & Risk

Large: about six pull requests. No engine code changes.

| Risk | Answer |
|---|---|
| Slower pull requests, against the owner's wish for faster builds | step 3 merges only when it is not slower, cold and warm |
| Compile paths change, so the cache starts empty once | planned for a quiet hour; parallel runners |
| A test finds its data only in this repository | the overlay for tests; step 1 lists such tests |
| Lab builds of uncommitted work get slower by the generation | measure in step 5; generate only what changed if it takes more than 10 seconds |
| A forbidden word stops a build, not only a publication | wanted on pull requests; on the lab host it is a warning |

Implementer: a Codex session that knows the build (codex-eng22). Review: bigcherry-3. bigcherry-2 for the publishing part of step 4.

## Standards



## Acceptance Criteria

- [ ] A release bundle, the public branch and a build by a user come from one tree and one script.
- [ ] The published tree is the one that was built and tested; anything else is refused.
- [ ] Builds in CI are not slower than before, cold and warm.
- [ ] No second compile of the fork exists, and the old build code is gone.
- [ ] Tests, gates, receipt and packing check at least what they check today.

## Notes

## Change Log

- 2026-12-30T03:44:10.524034+00:00 (created-by): Created by bigcherry-3
