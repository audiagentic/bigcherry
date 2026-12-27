---
id: RUM70
order: 9
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-23T04:52:03.102805+00:00'
breadth: ''
skill: intermediate
created-by: claude
work: M
priority: P1
---

# Publish every BC Radiance release, code and binaries, to the fork on GitHub and Codeberg without manual steps

## Description

Owner request, 2026-12-23, made stricter on 2026-12-24: every BC Radiance release appears in the public fork `bigcherry-radiance` on GitHub and on Codeberg by itself. Nobody starts it, repeats it or finishes it. Both hosts stay at the upstream release we are on, with the code of our version and a way to its binaries.

BigCherry's patches and components remain the only source of BC Radiance. The fork is generated from them, so that people can read it, clone it, build it and compare it with upstream.

| In the fork | Content | Moves |
|---|---|---|
| `main` | the unmodified upstream release we are pinned to | forward, at a pin bump |
| tags `v*` | upstream's own tags | never |
| `bc/<upstream tag>`, for example `bc/v2.12.1` | our newest release on that upstream version | forward, by one commit for every BC release |
| tags `bc-radiance-<version>` | each BC release, same name as in BigCherry | never |
| GitHub release for each such tag, from the first release without layouts | notes, and a copy of BigCherry's runtime bundle, checksum and receipt | never |

Codeberg gets the same commits and tags. Its README and tag texts link to the files on GitHub, because no key for Codeberg's release pages exists (step 9 adds them if the owner creates one). Nothing is ever forced. Binaries are never in Git.

The code is the full product source (owner, 2026-12-23): the patched engine, our kernel libraries, the helper worker, `bc-serve` and `bc-release`, scheduling, cache and recorder components, shipped configs and data, and one script that builds all of it without BigCherry.

The publisher runs as a small service in the development container, because the key for Codeberg is there and not in CI. Hosts, keys and operation: `docs/reference/build/ENGINE_FORK.md`.

## Steps

**Codeberg is deferred** (owner, 2026-12-27): upstream moves its hosting soon, so steps 8 and 9 are no longer part of this item. GitHub goes on (steps 6 and 7). Where this item says "both hosts", only GitHub counts.

Each step is one PR with its tests. Steps 1, 2, 4, 5 and 6 need no key and no card.

1. [x] **Generator.** `[fork]` settings, commits for one release in a local clone, checks A to D, `engine-fork generate`.
2. [x] **Reconcile, code.** Compare each configured host with BigCherry's releases, push what is missing, `engine-fork reconcile` and `status`. A host without an address is left out. Tested against local bare repositories, with one host and with two.
3. [x] **First push to GitHub.** Generate the newest release that contains `[fork]`, without pushing. bigcherry-3 reads the generated branch. Then one real pass, code only.
4. [x] **Copy the binaries.** (Off until `BC_FORK_FILES=1`.) GitHub release in the fork with the three files of BigCherry's release, byte for byte. Nothing is built for the fork. Tested against a fake `gh`. It can be merged now; it makes its first page with the first release that carries no layouts (RSC52 step 6).
5. [x] **Build script** and check E as a CI workflow on the public branch.
6. [x] **Early warning.** Generator check in pull request CI, and a CI watchdog that compares the configured public hosts with the newest release. No keys. It does not start the fork build. `engine-fork status` says when that check is due.
7. [ ] **Service** `radiance-fork` in the development container (audia-ci-dashboard repository), off by default. Switch it on for GitHub, then watch the next two releases without touching anything.
8. and 9. Left this item, 27 December: Codeberg. It becomes an item of its own when upstream's new host is known.

| Step | Depends on | Who |
|---|---|---|
| 1, 2, 3 | in order; nothing else delays the first push | codex-rum64-212, review and release of step 3 by bigcherry-3 |
| 4 | 2. The first page also needs RSC52 step 6 | codex-rum64-212 |
| 5, 6 | 2; in any order | codex-rum64-212 or another free member |
| 7 | 2; the container must be recreated once by the owner | agentbox |

Until step 7 is live, codex-rum64-212 runs a pass after each release. That is a stopgap, not the finished state.

10. [x] (#3714) **Tidy the generated tree, for the release after 2121.3.0.** Leave out experimental component sources; state the licence of our files; list new and modified files separately. One PR in `engine_fork.py`. Merge it only after 2121.3.0 is published: the publisher runs from `main`, so an earlier merge changes the reviewed commit id and needs a new review.

### Step 6 as built (28 December, bigcherry-2; reviewed by bigcherry-3)

PR CI: `radiance-fork-preview.yml` generates from the checked-out merge commit with a local tag, against a full mirror
clone, and `engine_fork_watch preview` checks the tree from `engine.toml` in general form. A test holds every `[fork] own`
path against the job's patterns. Daily: `radiance-fork-watch.yml` runs `engine_fork_watch watch` (24 hours of grace from
`published_at`, three tries for an unreachable host, one issue found by label and written only on a change). Operation:
`docs/reference/build/ENGINE_FORK.md`. State on 28 December: the fork holds `bc-radiance-2121.3.0` only; eight releases
are pending and a publisher dry run on main generates them all (#3945). Step 7 is what remains.

### Detail of the open steps (27 December, checked against the code by codex-rum64-212)

The fork build workflow checks the published result. Add a separate PR preview of the proposed tree, with no publisher credentials. Include paths for fork settings, owned components, shim, rewrite, recipe, pin and generator. Confirm the preview includes libexchange and kernel-shared/exchange, excludes serving snapshots and contains no private paths. Exercise the preview with a deliberate omitted input and an excluded layout.

Use the existing engine-fork status on a schedule with read-only access, explicitly unset BC_FORK_FILES and omit push keys. engine_fork_sync.run enters the file publication branch whenever that variable is 1. Test with stub hosts and no writes. Distinguish exit 2 (pending) from 1 (errors) and 0 (current). An unconfigured deferred host is not a failure. Check missing binary assets separately in read-only mode if required. The dashboard owner enables the service separately after a dry run, confirms a second pass makes no changes and observes two naturally occurring releases. No release for this test. Leave Codeberg deferred.

## Detailed Solution & Technical Design

### Trigger

A service in the development container runs one reconcile pass every 10 minutes. A pass asks GitHub for BigCherry's releases and compares both hosts with them. With nothing missing it makes no write call and ends within seconds.

| Question | Answer |
|---|---|
| Why not from the release workflow | the Codeberg key is on this host and stays there. CI cannot reach into the container |
| Missed releases (container off, network down) | the next pass publishes everything missing, oldest first |
| Interrupted pass | every write is one complete unit; the next pass continues with what is still missing |
| Two passes at once | a file lock; the second one ends at once |
| Stored state | none. What the hosts hold is the state |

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
    fetch upstream, GitHub, Codeberg into the publisher's own clone
    for r in wanted: publish_code(r); publish_files(r)
    report()

publish_code(r):
    found = {host: commit of tag r}                       # peeled and unpeeled ids
    both hosts and different            -> refuse(r), stop
    one host has it                     -> take it from there, never generate again
    none                                -> generate(r) on the head of bc/<tag of r>
        a check A to D fails            -> note it, go on with the next release, which names r as skipped
    for host in GitHub, Codeberg, if tag r is missing there:
        refuse if a v* tag there differs from upstream's
        refuse if main or bc/<tag> there is not an ancestor of what we push
        git push --atomic host  v<tag>  main  bc/<tag>  bc-radiance-<version>      # no +, no --force
        read back all four ids and compare
        an error: note it, go on with the other host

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

| | GitHub | Codeberg |
|---|---|---|
| Limit for one file | under 2 GiB | 512 MB reported by the server (checked 2026-12-24) |
| Total | no stated limit for release files | 1.5 GiB for releases, packages and attachments; Git storage 750 MiB |
| One bundle, 284,401,674 bytes (271 MiB) | fits | would fit; five fill the quota |
| Now | every release without layouts gets BigCherry's own three files | link and SHA-256 in the README of the branch and in the tag text |

BigCherry removes old bundles by its own rule. The links therefore point to the fork's GitHub release, which keeps them. The address follows from the tag, so it can be written before the page exists. If a release is published without a bundle, the text says so and links to the page.

With a Codeberg token (step 9): the newest three releases carry the files there, about 0.8 of 1.5 GiB. Older ones carry a link entry, which Codeberg's release API supports. A refused upload (413 or quota) becomes a link too. Upload and check the new file first, then turn the fourth into a link.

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

What belongs to the host is not in the repository. The service reads it from its environment:

| Variable | Meaning |
|---|---|
| `BC_FORK_ROOT` | folder with the publisher's clone, tool checkout, lock and log; all of it can be deleted and is made again |
| `BC_FORK_GITHUB`, `BC_FORK_CODEBERG` | the repository addresses. An empty one leaves that host out, without a warning |
| `BC_FORK_SSH_KEY` | file with the Codeberg deploy key |
| `BIGCHERRY_FORBIDDEN_TERMS` | the list for check D. The tool checkout is a fresh clone and has no local list, so the service must be given it |
| `BC_FORK_NOTIFY` | command that takes a subject and a text; empty means only the issue |

GitHub access is the `gh` already installed, which reads its token from the secret file at each call. It has push rights to the fork.

### Keys

Codeberg's key is a deploy key with write access to this one repository. Today it lies in the container's home folder. That folder is a host folder, so the key survives a rebuild of the container, but every process of the agents can read it, and nothing says that it matters.

Durable place: the host's secrets folder beside the GitHub token, mounted read-only as `/run/secrets/codeberg_deploy_key`, owned by the service's user with mode 0600. The owner puts it there, either the present key or, better, a new one, and then removes the old one from Codeberg and from the home folder. No agent moves it. The service works with either place, by `BC_FORK_SSH_KEY`.

```
GIT_SSH_COMMAND = ssh -F none -i $BC_FORK_SSH_KEY -o IdentitiesOnly=yes
                  -o StrictHostKeyChecking=yes -o UserKnownHostsFile=<codeberg host key kept in BigCherry>
                  -o BatchMode=yes -o ConnectTimeout=20
```

The publisher runs only BigCherry's own tool from `main`. It reads patches and components of a release as data. It never builds or starts them. Keys, tokens and addresses with credentials never appear in its log.

### Checks

Before any push:

- **A. Patched engine.** The tree of `P` is the source tree the release was built from: equal to a fresh `materialize_source` of the same plan, and to the source identity in the bundle's receipt where it gives one.
- **B. Own files.** For each `own` path the Git tree id in the fork equals the one in the release commit.
- **C. Nothing else.** `T` differs from the tree of `P` only below `bigcherry/`. `LICENSE` and `NOTICE` are upstream's.
- **D. Nothing private.** The forbidden-terms scan of added lines, commit and tag texts and names finds nothing. Upstream's own lines are not scanned. If the list of terms is missing or empty, the check fails.

In CI, started by hand:

- **E. It builds.** A clean clone of the public branch builds in the CI image with no BigCherry checkout. Every library and program of the bundle exists, and the kernel code is that of the release (`kernel_code_compare`). It is a manual check and not part of a release: the build took 102 minutes for 2121.3.0. Somebody starts it after a release in which `bigcherry/build.sh` or the upstream tag differs from the release before, or after a change to the generator. A fault here is repaired by the next release.

`publication.json` holds the release, its commit, the upstream tag and commit, the tree of `P`, the ordered patches with digests, and the name, size and SHA-256 of the bundle. The README says that the branch is generated, that files changed from upstream (Apache 2.0, section 4b), where to send changes, where the binaries are, and how to build.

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

### Reports

Two independent watchers, so that a dead service is noticed too.

| Watcher | Sees | Does |
|---|---|---|
| The service, after each pass | a refused release, a failed check, a host that failed for more than an hour | opens or updates the issue "Radiance fork is behind" in BigCherry, and sends the team one message when that state begins and one when it ends |
| A CI workflow, every 6 hours, without keys | `main`, `bc/<tag>` and the newest release tag on both public hosts, more than 6 hours behind | opens or updates the same issue |

The issue text says which host lacks what since when, the reason, and whether anyone has to act. It closes itself.

| Case | Result | Who acts |
|---|---|---|
| A host, the network or the container is down | the next pass catches up | nobody |
| No bundle, or its build failed | code after 24 hours, files when they exist | nobody for the fork |
| A check fails for a release | skipped, the next release carries the code | the fault is fixed in BigCherry as usual |
| Someone pushed to the fork by hand, or a tag differs | that host is left alone, nothing overwritten | a person decides |
| A key is revoked | that host falls behind, the other stays current | the owner renews it |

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

**Step 7, service.** One line in `start-all.sh`, like `tmp-cleaner`, and one script:

```sh
# radiance-fork.sh, started by:  run with_gh sh "$W" radiance-fork sh "$A/radiance-fork.sh"
while :; do
    if [ "${BC_FORK_ENABLED:-0}" = 1 ]; then
        timeout 45m python3 <tool checkout>/... engine-fork reconcile   # one pass, exit code ignored
    fi
    sleep "${BC_FORK_INTERVAL:-600}"
done
```

The dashboard then shows it with state, log, stop and start like the other services. A missing tool checkout is cloned by the script. The script must not exit on a failed pass. Tests there: disabled does nothing; a failing or hanging pass does not end the loop; TERM ends it at once.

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
| 7 | audia-ci-dashboard: `image/agents/radiance-fork.sh`, `image/agents/start-all.sh`, its tests and README |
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
- The publisher depends on this host. If it is off, the fork is late, not wrong, and the CI watchdog says so. Moving it to CI later needs keys there and no other change, as one pass is one command.
- The GitHub token used here can write to more than the fork. The publisher adds no new right, but a token limited to the fork would be safer.
- `[fork]` must be in a release before anything can be published, so the first publication waits for the first release after step 1.

## Standards



## Acceptance Criteria

Each criterion is judged on GitHub alone. The item closes with steps 6 and 7.

- Three consecutive BC releases reach both hosts with no command typed by anyone. In a test setup, one of them is made while a host is unreachable.
- Both hosts show the same ids for `main`, `bc/<tag>` and every release tag.
- `main` is the pinned upstream release with no commit of ours. After the next pin bump it has moved and the new `bc/` branch exists, again without a command.
- From the first release without layouts, each GitHub release of the fork has bundle, checksum and receipt with the same SHA-256 as BigCherry's, and no build ran for the fork. The README of the branch on Codeberg leads to them.
- A clean clone builds the engine, all our libraries, the helper worker and `bc-serve` with one command, and the kernel code is that of the release.
- With the service stopped for a day, the watchdog's issue appears, and it closes by itself after the service is back.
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

## Change Log

- 2026-12-23T04:52:03.102805+00:00 (created-by): Created by claude
- 2026-12-23T04:52:47.656185+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T02:33:32.616850+00:00 (updated-by): Updated: section:notes
- 2026-12-24T06:45:43.006604+00:00 (updated-by): Updated: section:steps, section:code_samples, section:acceptance_criteria, section:notes
- 2026-12-24T10:49:05.281817+00:00 (updated-by): Updated: section:notes
