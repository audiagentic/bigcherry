---
id: RUM70
order: 9
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-23T04:52:03.102805+00:00'
breadth: ''
skill: intermediate
created-by: claude
work: M
priority: P1
---

# Publish every BC Radiance release, code and binaries, to the fork on GitHub without manual steps

## Description

Owner request, 2026-12-23, made stricter on 2026-12-24: every BC Radiance release appears in the public fork `bigcherry-radiance` on GitHub by itself. Nobody starts it, repeats it or finishes it. The fork stays at the upstream release we are on, with the code of our version and a way to its binaries.

BigCherry's patches and components remain the only source of BC Radiance. The fork is generated from them, so that people can read it, clone it, build it and compare it with upstream.

| In the fork | Content | Moves |
|---|---|---|
| `main` | the unmodified upstream release we are pinned to | forward, at a pin bump |
| tags `v*` | upstream's own tags | never |
| `bc/<upstream tag>`, for example `bc/v2.12.1` | our newest release on that upstream version | forward, by one commit for every BC release |
| tags `bc-radiance-<version>` | each BC release, same name as in BigCherry | never |
| GitHub release for each such tag, from the first release without layouts | notes, and a copy of BigCherry's runtime bundle, checksum and receipt | never |

Nothing is ever forced. Binaries are never in Git.

The code is the full product source (owner, 2026-12-23): the patched engine, our kernel libraries, the helper worker, `bc-serve` and `bc-release`, scheduling, cache and recorder components, shipped configs and data, and one script that builds all of it without BigCherry.

The publisher runs as a CI job in `audiagentic/bigcherry` (owner, 28 December; it replaces the planned service in the development container). Operation and keys: `docs/reference/build/ENGINE_FORK.md`.

## Steps

**Codeberg is out of scope** (owner, 2026-12-28): upstream moves its hosting soon. Revisit when upstream has moved hosts; that would be a new item. The publisher's code still accepts a second host, and the mirror workflow (`radiance-mirror-sync.yml`), which fetches upstream, stays as it is.

Each step is one PR with its tests. Steps 1, 2, 4, 5 and 6 need no key and no card.

1. [x] **Generator.** `[fork]` settings, commits for one release in a local clone, checks A to D, `engine-fork generate`.
2. [x] **Reconcile, code.** Compare each configured host with BigCherry's releases, push what is missing, `engine-fork reconcile` and `status`. A host without an address is left out. Tested against local bare repositories, with one host and with two.
3. [x] **First push to GitHub.** Generate the newest release that contains `[fork]`, without pushing. bigcherry-3 reads the generated branch. Then one real pass, code only.
4. [x] **Copy the binaries.** (Off until `BC_FORK_FILES=1`.) GitHub release in the fork with the three files of BigCherry's release, byte for byte. Nothing is built for the fork. Tested against a fake `gh`. It can be merged now; it makes its first page with the first release that carries no layouts (RSC52 step 6).
5. [x] **Build script** and check E as a CI workflow on the public branch.
6. [x] **Early warning.** Generator check in pull request CI, and a CI watchdog that compares the configured public hosts with the newest release. No keys. It does not start the fork build. `engine-fork status` says when that check is due.
7. [x] **CI publish job** (owner, 28 December, in place of the container service). `radiance-fork-publish.yml` runs after the release bundle workflow, daily and by hand (dry run by default), with the deploy key in the secret `RADIANCE_FORK_SSH_KEY`. The same change gives each `bc/` branch a BigCherry section above upstream's README and makes `build.sh` build every GPU family by default. Proved by a dry run in CI, a pass started by hand (2130.7.0) and a release published untouched (2130.8.0); see Notes for what stays unproven.
8. and 9. Dropped: they were Codeberg.

| Step | Depends on | Who |
|---|---|---|
| 1, 2, 3 | in order; nothing else delays the first push | codex-rum64-212, review and release of step 3 by bigcherry-3 |
| 4 | 2. The first page also needs RSC52 step 6 | codex-rum64-212 |
| 5, 6 | 2; in any order | codex-rum64-212 or another free member |
| 7 | 2; the deploy key, which the owner made | bigcherry-2, reviewed by bigcherry-3 |

The default branch of the GitHub fork is set by hand once per upstream version: the deploy key cannot change it.

10. [x] (#3714) **Tidy the generated tree, for the release after 2121.3.0.** Leave out experimental component sources; state the licence of our files; list new and modified files separately. One PR in `engine_fork.py`. Merge it only after 2121.3.0 is published: the publisher runs from `main`, so an earlier merge changes the reviewed commit id and needs a new review.

### Step 6 as built (28 December, bigcherry-2; reviewed by bigcherry-3)

PR CI: `radiance-fork-preview.yml` generates from the checked-out merge commit with a local tag, against a full mirror
clone, and `engine_fork_watch preview` checks the tree from `engine.toml` in general form. A test holds every `[fork] own`
path against the job's patterns. Daily: `radiance-fork-watch.yml` runs `engine_fork_watch watch` (24 hours of grace from
`published_at`, three tries for an unreachable host, one issue found by label and written only on a change). Operation:
`docs/reference/build/ENGINE_FORK.md`. State on 28 December: the fork holds `bc-radiance-2121.3.0` only; eight releases
are pending and a publisher dry run on main generates them all (#3945). Step 7 followed the same day.

### Detail of the open steps (27 December, checked against the code by codex-rum64-212)

The fork build workflow checks the published result. Add a separate PR preview of the proposed tree, with no publisher credentials. Include paths for fork settings, owned components, shim, rewrite, recipe, pin and generator. Confirm the preview includes libexchange and kernel-shared/exchange, excludes serving snapshots and contains no private paths. Exercise the preview with a deliberate omitted input and an excluded layout.

Use the existing engine-fork status on a schedule with read-only access, explicitly unset BC_FORK_FILES and omit push keys. engine_fork_sync.run enters the file publication branch whenever that variable is 1. Test with stub hosts and no writes. Distinguish exit 2 (pending) from 1 (errors) and 0 (current). An unconfigured deferred host is not a failure. Check missing binary assets separately in read-only mode if required. The publish job is proved by a dry run, a second pass that changes nothing and two releases published untouched. No release for this test. Leave Codeberg deferred.

## Detailed Solution & Technical Design

### Trigger

The CI job runs one reconcile pass when "Radiance release bundle" ends, once a day, and by hand. A pass asks GitHub for BigCherry's releases and compares the fork with them. With nothing missing it makes no write call.

| Question | Answer |
|---|---|
| Missed releases or an interrupted pass | the next pass publishes everything missing, oldest first; every write is one complete unit |
| Two passes at once | one concurrency group and a file lock |
| Stored state | none. What the host holds is the state |

A release is taken up when its runtime bundle is attached. That takes 30 to 55 minutes for a new build. If there is no bundle 24 hours after the release, the code is published without it and the files follow when they exist.

### What one release becomes in Git

```
P = upstream tag -> one commit per production patch, in the build's order
    author, committer fixed; date = date of the upstream tag's commit
    title = patch id, body = its SUMMARY.md, trailers Patch-Id, Patch-Digest
T = tree of P + our own files below bigcherry/ + README.md, build.sh, publication.json
B = commit(tree = T,
           parents = [head of bc/<tag>, if the branch exists] + [P, if P is not already in it],
           date = date of the BigCherry release commit,
           title "BC Radiance <version>", trailers BigCherry-Release, BigCherry-Commit)
branch bc/<tag> -> B
tag bc-radiance-<version> -> B, annotated, same date, text = where the files are and their SHA-256
```

- The same patches give the same `P`, so most releases add a single commit. When a patch changes, the new series comes in as second parent.
- `git log --first-parent bc/v2.12.1` lists our releases. `git diff` between two release tags shows what changed between them.
- The branch always moves forward, because the old head is the first parent. The tree is replaced completely, so a removed patch leaves nothing behind.
- A new upstream tag starts a new branch. The old one stays as it is.

### Reconcile

```
pass():
    take the lock or end
    tool checkout = origin/main of BigCherry             # own folder, never the primary checkout
    wanted = published bc-radiance releases whose commit has [fork] in engine.toml, oldest first,
             ready(r) = bundle attached or older than 24 h
    fetch upstream and GitHub into the publisher's own clone
    for r in wanted: publish_code(r); publish_files(r)
    report()

publish_code(r):
    the fork has tag r                    -> take it from there, never generate again
    else                                  -> generate(r) on the head of bc/<tag of r>
        a check A to D fails              -> note it, go on with the next release, which names r as skipped
    if tag r is missing in the fork:
        refuse if a v* tag there differs from upstream's
        refuse if main or bc/<tag> there is not an ancestor of what we push
        git push --atomic  v<tag>  main  bc/<tag>  bc-radiance-<version>      # no +, no --force
        read back all four ids and compare

publish_files(r):                                         # GitHub; copies, never builds
    no bundle in BigCherry's release          -> no page yet, the next pass looks again
    a layout or heat file in the bundle       -> no page for r, noted once, not a failure
    page = release for tag r in the fork; create as draft with the release notes if missing
    download the three files of BigCherry's release for the same tag
    check the SHA-256, and the receipt's tag, runtime identity and source tree
    upload unchanged those the page lacks
    read back name, size and SHA-256; all three must equal BigCherry's
    publish the draft
```

`main` moves only forward, to the upstream tag the newest published release is pinned to. It is not upstream's newest release.

If one release fails a check, for example because of a private path in a component, the next good release carries the code and names the skipped one. The fork catches up without anyone acting.

### Binaries

GitHub release files, under 2 GiB each; a bundle is 271 MiB. Every release without layouts gets BigCherry's own three files. BigCherry removes old bundles by its own rule; the fork's GitHub release keeps them. The address follows from the tag, so it can be written before the page exists.

### Settings

```toml
[fork]                                   # engines/radiance/engine.toml, read from the release commit
branch = "bc/{tag}"
source = "radiance"                      # the recipe source that is published
prefix = "bigcherry"                     # where our own files go in the fork
own    = ["engines/radiance/components", "engines/radiance/shim", "engines/radiance/rewrite",
          "engines/radiance/configs", "engines/radiance/archs.yaml", "engines/radiance/calibration.yaml",
          "engines/radiance/helper_profile.yaml",
          "tools/lab/radiance/heat",                 # expert lists the configs name
          "docs/design/serving-manifest-v2",         # read by the serving and moe-remote tests
          "tools/tests/fixtures/calibration"]        # read by the serving tests
```

The first release that contains `[fork]` is the first one published, and it brings all patches with it. Our files keep their BigCherry path below `bigcherry/`. The components find each other by relative path (`../../shim`), so they build there without a change.

What belongs to the host is not in the repository. The publisher reads it from its environment, which the publish job sets:

| Variable | Meaning |
|---|---|
| `BC_FORK_ROOT` | scratch folder for the publisher's clone and lock |
| `BC_FORK_GITHUB` | the fork's public address. `BC_FORK_CODEBERG` is left unset |
| `BIGCHERRY_FORBIDDEN_TERMS` | the list for check D, from the secret `FORBIDDEN_TERMS` |

### Keys

A deploy key with write access to `audiagentic/bigcherry-radiance` only, in the Actions secret `RADIANCE_FORK_SSH_KEY` of `audiagentic/bigcherry`. Only the publish job reads it. The job has no `pull_request` trigger and checks out the default branch. GitHub's host key is pinned in the workflow; reads stay anonymous over https and only pushes use the key. The publisher reads patches and components of a release as data and never builds or starts them.

### Checks

Before any push:

- **A. Patched engine.** The tree of `P` is the source tree the release was built from: equal to a fresh `materialize_source` of the same plan, and to the source identity in the bundle's receipt where it gives one.
- **B. Own files.** For each `own` path the Git tree id in the fork equals the one in the release commit.
- **C. Nothing else.** `T` differs from the tree of `P` only below `bigcherry/`. `LICENSE` and `NOTICE` are upstream's.
- **D. Nothing private.** The forbidden-terms scan of added lines, commit and tag texts and names finds nothing. Upstream's own lines are not scanned. If the list of terms is missing or empty, the check fails.

In CI, started by hand:

- **E. It builds.** The fork's tree builds in the CI image with no BigCherry checkout, one job per GPU family. For a published tag the gfx1201 job also finds every library and program of the bundle and the same kernel code (`kernel_code_compare`). An empty tag builds what the dispatched commit would publish. It is a manual check and not part of a release.

`publication.json` holds the release, its commit, the upstream tag and commit, the tree of `P`, the ordered patches with digests, and the name, size and SHA-256 of the bundle. The README says that the branch is generated, that files changed from upstream (Apache 2.0, section 4b), where to send changes, where the binaries are, and how to build.

### Build script

`bigcherry/build.sh` is generated from `engine.toml` and the `component.toml` files, so there is no second list to keep. It does what `runtime_bundle.build_runtime` does:

```
build.sh --rocm DIR --out DIR [--targets LIST]     # default: [fork] targets, every GPU family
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

### Reports

Two independent watchers, so that a publisher that never ran is noticed too.

| Watcher | Sees | Does |
|---|---|---|
| The publish job | a refused release, a failed check, an unreachable host | the run fails, and the watch below opens the issue |
| The daily watch workflow, without keys | releases published more than 24 hours ago and not in the fork | opens or updates the issue |

The issue text says what the fork lacks since when, the reason, and whether anyone has to act. It closes itself.

| Case | Result | Who acts |
|---|---|---|
| A host, the network or the container is down | the next pass catches up | nobody |
| No bundle, or its build failed | code after 24 hours, files when they exist | nobody for the fork |
| A check fails for a release | skipped, the next release carries the code | the fault is fixed in BigCherry as usual |
| Someone pushed to the fork by hand, or a tag differs | the fork is left alone, nothing overwritten | a person decides |
| A key is revoked | the fork falls behind | the owner renews it |

## Code Samples & Guidance

**Step 1, generator.** Uses the build's own functions: `campaign.source.source_plan_for`, `campaign.build.materialize_source` and `patch.apply`. No second way to apply a patch.

```python
def series(clone, plan, upstream_commit) -> str:              # P
    tree = temporary worktree of clone at upstream_commit
    head = upstream_commit
    for patch in plan.patches:                                # the build's order, not recipes.toml's
        changed = apply with the build's function, digest checked
        if not changed: raise CheckFailed("patch changes nothing", patch.id)
        git add -f -- exactly the files the patch names, deletions included
        head = commit_tree(write_tree(), [head], patch_message(patch), date=upstream_date)
    return head

def release_commit(clone, release, previous) -> str:          # B
    P = series(...)
    index = tree of P
    for path in fork.own: read-tree --prefix=<prefix>/<path> <release commit>:<path>
    add README.md, build.sh, publication.json below <prefix>/
    run checks A to D on (P, write_tree(), all messages)
    parents = [previous] if previous else []
    if not previous or not is_ancestor(P, previous): parents.append(P)
    return commit_tree(tree, parents, message, date=release_date)
```

The release commit's objects have to be in the clone for `read-tree`; fetch that one commit from BigCherry without tags and never push it. The own files need no second scan of history: only the resulting tree and texts become public.

Tests: same input gives the same id twice; second release with equal patches has one parent; a changed patch gives two; a removed patch leaves no file; executable bits and symbolic links survive; one changed byte in a patched or own file fails A or B; a private path in a file, a patch summary or a tag text fails D; a missing list of terms fails D; every `[components]` folder and `repo-inputs` file is covered by `own`.

**Step 2, code.** All Git writes go through one function, which refuses `+`, `--force`, `--delete`, `--mirror` and empty source refs.

Tests, with two local bare repositories as hosts: first release; five releases at once; either host one or several releases behind; a pass stopped after each single write and then repeated; one host unreachable; pin bump with a late release on the old tag; foreign commit on `main` or `bc/`; different tag on the two hosts; changed upstream tag; failing release skipped and named by the next; two passes at once. After each: equal ids on both hosts, every earlier head an ancestor of the next, and no write call when nothing is missing.

**Step 4, files.** `gh release` with `--repo` and `--verify-tag`. Tests with a fake `gh`: draft left by a stopped pass is completed; one of three files missing; wrong checksum or a receipt for another tag refused; bundle arrives after 24 hours; reused bundle whose receipt names an earlier release accepted.

**Step 6, watchdog.** `git ls-remote` on the public addresses and the public release list. Permissions: read contents, write issues.

**Step 10, tidy the tree.** Take the experimental components from their own `component.toml`, as the build script already does. A path list in `[fork] exclude` does not work: `settings()` refuses an excluded path that `[components]` names, and the list would need an edit for each new experimental library.

```python
experimental = [path for name, path in declaration["components"].items()
                if components[name].get("experimental", False)]      # component.toml of the release commit
excluded = [*fork.get("exclude", []), *experimental]
# settings(): check only the other components against own/exclude
# product_tree(): skip everything below `excluded`

# README, from `git diff --no-renames --name-status <upstream> <patched>`:
#   M -> "Modified upstream files", A -> "Files added by the patches", D -> "Removed upstream files"; omit empty lists
# README, licence: the text follows BigCherry's LICENSE (Apache 2.0) and names the third-party licence files
#   that are in the tree
```

Tests: an experimental component leaves no file in the tree and no line in `build.sh`; a production component that builds after an experimental one is refused, as today; a component whose flag is removed appears in the next release; an excluded production component is still refused; an added, a modified and a deleted file each appear in the right list.

## Files

| Step | Files |
|---|---|
| 1 | `engines/radiance/engine.toml` (`[fork]`), `tools/bigcherry/core/engines.py`, `tools/bigcherry/release/engine_fork.py`, `tools/bigcherry/cli/main.py`, `tools/bigcherry/cli/engine_scope.py`, `tools/tests/release/test_engine_fork_generate.py` |
| 2 | `tools/bigcherry/release/engine_fork_sync.py`, the public Codeberg host key beside it, `tools/tests/release/test_engine_fork_sync.py` |
| 4 | `tools/bigcherry/release/engine_fork_files.py`, `tools/tests/release/test_engine_fork_files.py` |
| 5 | `tools/bigcherry/release/engine_fork_build.py`, `.github/workflows/radiance-fork-build.yml` |
| 6 | `.github/workflows/pr-ci.yml`, `.github/workflows/radiance-fork-watch.yml` |
| 7 | `.github/workflows/radiance-fork-publish.yml`, `radiance-fork-build.yml`, `engine_fork.py`, `engine_fork_build.py`, `engines/radiance/engine.toml` |
| 3, 7, 8 | `docs/reference/build/ENGINE_FORK.md`, `RELEASES.md`, `PIN_BUMP.md` |

## Validation

Tried 2026-12-23 in a scratch clone of the fork, with no push and no card:

- 50 production patches of main applied one at a time on v2.12.0: 50 commits, none empty.
- With the 49 patches of an existing build, the last tree is `be14b81eba504ff288ad87ac33232bb0ede199e8`. That is the source tree id in that build's record.
- Two runs gave the same commit ids.
- `components`, `shim`, `rewrite` and `configs` have the same tree ids in the fork as in BigCherry.
- From that clone alone, the engine and all seven separately built components configure without error. For the components, the installed engine package came from an existing build. **Nothing was compiled**, so check E is still open.

Checked 2026-12-24:

- GitHub: the installed `gh` has push rights to the fork. It holds `main` at v2.12.1 and upstream tags, no `bc/` branch.
- Codeberg: the repository exists and a real push with the deploy key worked (reported by the lead). File limit, quota and link entries: see Binaries.
- The home folder with the key is a mounted host folder.

The tests of each step are listed under Code Samples & Guidance. Steps 3, 7 and 8 check the whole on the real hosts.

## Effort & Risk

Medium to large: six small PRs. The build code already applies the patches and names the tree.

- Publishing something private cannot be taken back. Checks A to D therefore run in pull requests and again before each push, and D fails when it cannot check.
- If the publish job fails, the fork is late, not wrong, and the watch says so.
- The GitHub token used here can write to more than the fork. The publisher adds no new right, but a token limited to the fork would be safer.
- `[fork]` must be in a release before anything can be published, so the first publication waits for the first release after step 1.

## Standards



## Acceptance Criteria

The item closed on 28 December with steps 6 and 7. The criteria below are the original ones; the closing note says which are not met or not proven.

- Three consecutive BC releases reach the fork with no command typed by anyone. In a test setup, one of them is made while the host is unreachable.
- A second pass changes nothing: `main`, `bc/<tag>` and every release tag keep their ids.
- `main` is the pinned upstream release with no commit of ours. After the next pin bump it has moved and the new `bc/` branch exists, again without a command.
- From the first release without layouts, each GitHub release of the fork has bundle, checksum and receipt with the same SHA-256 as BigCherry's, and no build ran for the fork.
- A clean clone builds the engine, all our libraries, the helper worker and `bc-serve` with one command, and the kernel code is that of the release.
- A release the publisher has not taken for a day makes the watch open its issue, which closes by itself after the next good pass.
- A pass with nothing to do makes no write call.

- From the release after 2121.3.0, the fork holds no source of a component marked experimental, and its README states the licence of `bigcherry/` and separates added from modified files.

## Notes

- 2026-12-27, owner: publishing releases to Codeberg is deferred, because upstream moves its hosting soon. The move also touches how we fetch upstream, which is separate from publishing: `upstream` and `fetch-url` in `engines/radiance/engine.toml`, the clone addresses in `radiance-build.yml`, and both addresses in `radiance-mirror-sync.yml` name Codeberg. Change these when upstream announces the new address; until then they stay as they are.

- 2026-12-24 (AEDT): owner, by way of the lead: every release and not only pin bumps, no manual step, both hosts, binaries as release files. This replaces the design with a fixed branch for each pin bump and a `fork` phase in `pin-release`.
- 2026-12-24: the publisher runs in the development container, because the only Codeberg key is there and no Codeberg token exists. A CI workflow with its own keys was the alternative; it needs a GitHub App and a Codeberg token from the owner.
- Implementer: codex-rum64-212 (lead, 2026-12-24). Step 7: agentbox. bigcherry-3 reviews every step.
- Links from component documents to other BigCherry documents do not work in the fork. The README there links to BigCherry instead.

- 2026-12-24 (AEDT): step 3, bigcherry-3 read the preview of `bc-radiance-2121.3.0` and approved exactly commit `4a83dfd5b38793093c8d75b46184b2ccfb59fe2c`. The tree was not built. The lead publishes it after Gate E on the released 2121.3.0 passes. That tag contains the `libr3d-exp` sources, which its build script does not build; step 10 removes experimental sources from later releases. After the push, the fork build workflow on the tag is the first build of that tree.

- 2026-12-24 (AEDT), owner: "Shouldn't we just be moving the releases we build as part of the ci and not rebuilding in the fork". So the fork's release page gets a copy of the bundle, checksum and receipt that BigCherry's CI made. There is no build for each fork release. The fork build stays as a manual check that the published source builds; it passed once, on `bc-radiance-2121.3.0`.
- What still ties the copied binaries to the published source without a build: check A compares the fork's patched tree with the source tree in the bundle's receipt, and check B compares our own files with the release commit.
- The release pages wait for the first release without layouts (RSC52 step 6). Earlier releases stay in the fork as code and tags only. For them the fork makes no page and reports no fault.
- Step 3 is done: the fork holds `bc/v2.12.1` and the tag `bc-radiance-2121.3.0` at the reviewed commit.

### Closed, 28 December 2026

Owner: "If the release is working and will continue to work then it can be closed".

**Shown:**

- `bc-radiance-2130.8.0` reached the fork with no command typed. Its bundle was attached at 07:24 UTC, the publish job started by itself at 07:25 and pushed one commit to `bc/v2.13.0` and the tag at 07:26, without an error.
- Before that, a dry run and a pass started by hand published 2130.7.0. The commit the dry run announced is the commit that was pushed.
- The fork holds the tags of all eleven releases from 2121.3.0 to 2130.8.0.
- The watch opened its issue on 27 December while releases were missing, and closed it by itself an hour later once they were published.

**Not shown, or different from the criteria:**

- One release went through untouched, not three in a row, and none while the host was unreachable. A missed release is taken by the daily pass, which has not run on its schedule yet.
- No new upstream version has been published by the CI job. The owner then sets the fork's default branch by hand, because the deploy key cannot.
- The fork has code and tags only. Copying the bundle, checksum and receipt is built and tested, but off until the owner sets `BC_FORK_FILES=1` for the job.
- Codeberg left the item. Publishing there would be a new item.

If a pass fails, the watch reports it after 24 hours and that is the place to start. Operation: `docs/reference/build/ENGINE_FORK.md`.

## Change Log

- 2026-12-23T04:52:03.102805+00:00 (created-by): Created by claude
- 2026-12-23T04:52:47.656185+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T02:33:32.616850+00:00 (updated-by): Updated: section:notes
- 2026-12-24T06:45:43.006604+00:00 (updated-by): Updated: section:steps, section:code_samples, section:acceptance_criteria, section:notes
- 2026-12-24T10:49:05.281817+00:00 (updated-by): Updated: section:notes
- 2026-12-28, owner: Codeberg dropped from this item; revisit when upstream has moved hosts. Text above that records 2026-12-23 and 24 checks of Codeberg is history.
- 2026-12-28T07:34:15.524109+00:00 (state-transition): State: pending → completed
