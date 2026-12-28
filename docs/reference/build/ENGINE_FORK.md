# Engine fork: `bigcherry-radiance` on GitHub

BigCherry's patches and components are the source of BC Radiance. The fork is a **generated publication** of each
release: upstream Radiance plus everything we add, as ordinary Git history that anyone can read, compare and build.
Nobody edits it, and nobody publishes it by hand.

**Status.** Each release reaches GitHub by itself as code and tags; 2130.8.0 was the first with no command typed.
Copying the binaries is built but off. [RUM70](../../planning/completed/patching-radiance-upstream/RUM70.md) records the
design and what is not proven yet.
Builds, checks and the publisher fetch Radiance from the fork itself, which holds upstream's commits and
version tags unchanged; [pin bump](PIN_BUMP.md) says how a new upstream version gets there.

## Standalone build

From a new generated fork checkout, run `bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build`.
Use the release build image for the matching compiler, SDK and FFmpeg headers. Set
`CC=gcc-14`, `CXX=g++-14` and optionally `CMAKE_BUILD_PARALLEL_LEVEL`. Use a fresh
output directory per release.

The default GPU targets are `[fork] targets` in `engines/radiance/engine.toml`: gfx1201 and gfx12-generic (RDNA4),
gfx11-generic and gfx1100 (RDNA3), gfx1150, gfx1151 and gfx1152 (RDNA3.5), gfx10-3-generic and gfx1030 (RDNA2), and
gfx906 and gfx908. `--targets` takes a shorter semicolon list and compiles much faster. Each BigCherry component builds
for the cards in its own `component.toml`, whatever the list says. `libr3d` and `libr2d` are upstream libraries that a
component builds for one card; when the engine build made the library for more cards, that file is kept (`[fork]
engine-builds`). Name gfx1100 or gfx1030 in a narrowed list if the list names another card of the same family.

BigCherry's release bundle holds less: its engine is built for gfx1201 only, with the components' gfx1100 and gfx1030
libraries. It lacks gfx12-generic, gfx11-generic, gfx115x, gfx10-3-generic, gfx906 and gfx908, and BigCherry tests
none of those.

The engine lives in `../build/bin`. Set `RADIANCE_HOME` to the absolute path of
`../build/radiance_home`, which includes the worker, libraries and serving tools.
Supply local layouts and heat files. Run integration tests in BigCherry.

The **Radiance fork build** workflow checks that the source still builds. It is a manual check and not part of a
release. It builds the default targets in one job per GPU family, so each fits a hosted runner. Dispatch it with a
`bc-radiance-X.Y.Z` tag to check a published release: the gfx1201 job also compares programs and libraries with the
release archive and device code with `kernel_code_compare.py`, and caches success by the SHA-256 checksums of the
bundle and build script. Dispatch it with an empty tag to build the tree that the dispatched commit would publish, before
any release. Run it when `bigcherry/build.sh`, the generator or the upstream tag has changed.

## Source reconciliation

Use a clean BigCherry checkout of main with all release tags fetched, the project Python environment,
an authenticated GitHub CLI, and a full local Radiance clone with the upstream tags.
Set `BC_FORK_ROOT` to a scratch directory. Set `BC_FORK_GITHUB` to the public HTTPS fork URL.
Leave `BC_FORK_CODEBERG` empty until access is configured. The report lists unconfigured hosts.
Use credential-free URLs and configure authentication outside the command. The publisher needs
`BIGCHERRY_FORBIDDEN_TERMS` when the checkout has no local terms list.

```sh
python3 -m bigcherry engine-fork status --upstream "$UPSTREAM"
python3 -m bigcherry engine-fork reconcile --upstream "$UPSTREAM" --dry-run
```

The preview path in the JSON report contains the local bare repository. Inspect the named
branch and annotated tag. Omitting `--dry-run` writes to the configured hosts. The first public
write requires review of the exact generated release commit. Use `--github OWNER/REPO` to
override the repository linked by the source tag. The generated README and tag point at
source even when there is no binary release page.

The source fork omits operational layouts, heat files,
layout snapshots and the install test archive. Supply your own configs. Run the layout
integration tests in BigCherry, where those fixtures are available.

Exit 0 means success or another pass already holds the lock. Status exits 2 for missing refs.
A failed check or host error exits 1. The tool runs once. It never waits for another pass.
An eligible release awaiting its bundle holds later releases until its bundle arrives or it
reaches 24 hours. Drafts and releases without fork settings do not hold the queue.
A generation check failure reports its reason and exits 1 on that pass. Once a later release
records the skipped tag, subsequent runs list it under `skipped` without changing the exit code.

If a host joins later it copies existing release objects, including annotated tags.
Codeberg has no key selection and no pinned host key yet. Leave that host disabled until a new plan item adds them.

## Feature page

The fork holds `bigcherry/docs/BIGCHERRY_FEATURES.md`, linked from `bigcherry/README.md`: the feature page committed at
the release, with its relative links turned into links to BigCherry at that tag. A release without the page has none. It
is scanned for private text like every file the generator writes.

## The branch's front page

A `bc/` branch's `README.md` is upstream's README with a BigCherry section above it: that the branch is not upstream,
the BigCherry version, what is added, how to build, and links to `bigcherry/README.md` and the feature page. It is the
one file outside `bigcherry/` that the publisher writes, and it checks that upstream's text below is unchanged. `main`
and the upstream tags hold no commit of ours.

## Image packaging edits (RUM72, not published)

`engines/radiance/fork/packaging.toml` holds the edits to upstream's `Dockerfile`, `docker/build.sh`, `docker/licenses.sh` and `build.sh`
for BigCherry's image; `tools/bigcherry/release/engine_fork_packaging.py` applies them, each exactly once, and
`tools/tests/patch/test_fork_packaging.py` checks them against the pinned upstream. `engine-fork generate --packaging`
adds them as one commit, "BigCherry packaging", between the patch commits and the release commit, and then checks
that outside `bigcherry/` the tree differs from the patched engine by exactly these edits and the README front page
(bytes and file modes). `publication.json` then holds `packaging` (that commit and the sha256 of `packaging.toml`);
`source_tree_oid` stays the patched engine. `reconcile` does not ask for them, so the published fork does not have them, and no image has
been built. PR preview CI generates with the flag.

- The image installs a published release with `bc-release install` (folder given as `docker/build.sh -R DIR`); nothing
  of it is stripped or rebuilt. `docker build --target build` compiles this branch only to compare device code.
- ROCm 7.2.4, the SDK part kept at `/opt/rocm-7.2.4`; FFmpeg 6.1.7 built with upstream's LGPL configure line.
- Upstream's LLVM, test and pdfium steps are left out: the LLVM patch is for ROCm 10.1, the release is tested by
  BigCherry's CI and carries no pdfium.
- Fetching a model by its Hugging Face name does not work: the release holds no `hfget.sh`.
- The entry point is `bc-serve front`; plain `radiance` is `--entrypoint radiance`.

When a pin bump changes replaced text, the test names the edit: compare upstream's new text, update the edit and the
`sha256` of a span.

## Early warning

Two checks say that publication would fail or has not happened. Neither holds a key of the fork or writes to it.

- **Pull requests.** When a change touches what the generator reads, PR CI generates the tree from the checked-out commit
  (**Radiance fork preview**, part of `ci-pass`). It runs the generator's own checks, then checks that every component that
  is not experimental has files and that no excluded path is there. It does not build the tree, so a file that a build
  reads but no setting declares shows only in the fork build workflow.
- **Daily.** **Radiance fork watch** runs `engine-fork status` against the public GitHub fork. It keeps one issue with the
  label `fork-watch` when a release has been published for more than 24 hours and is not in the fork, or when the status
  run fails (an unreachable host is tried three times). The issue is rewritten only when its text changes and closes by
  itself. Release pages with binaries are not checked.

## Repositories

| Name | Role | Remote in a working copy |
|---|---|---|
| upstream Radiance (Codeberg, `StillDeadcode/radiance`) | origin of the code, Apache 2.0; unreachable since 24 December 2026 | none |
| `bigcherry-radiance` on GitHub | published copy, code and tags; the source every build fetches | `origin` |
| `bigcherry-radiance` on Codeberg | deferred (owner, 27 December): not written. Meant as a published copy that links to the binaries | `codeberg` |

The publisher writes GitHub only.

| Branch, tag or page | Content |
|---|---|
| `main` | the unmodified upstream release we are pinned to; moves forward only, no commit of ours |
| `v*` | upstream's own tags |
| `bc/<tag>`, for example `bc/v2.12.1` | generated: our newest release on that upstream version. One new commit for each BC release, never forced |
| `bc-radiance-<version>` | generated tag for each BC release, same name as in BigCherry |
| GitHub release of each such tag, from the first release without layouts; off today, see [Binaries](#binaries) | notes, and BigCherry's own runtime bundle, checksum and receipt |

`git diff v2.12.1 bc/v2.12.1` shows all our changes, and `git log --first-parent bc/v2.12.1` our releases. Upstream's
`LICENSE`, `NOTICE` and copyright headers stay as they are.

## How it is published

The workflow **Radiance fork publish** (`.github/workflows/radiance-fork-publish.yml`) runs the publisher from the
default branch of BigCherry:

| Started by | When |
|---|---|
| the end of **Radiance release bundle** | a new release has its bundle |
| a daily schedule | catches a release without a bundle (published as code after 24 hours) and a failed pass |
| hand (`workflow_dispatch`) | `dry-run`, on by default, reports what a pass would push and pushes nothing |

Each pass compares the public fork with BigCherry's releases and publishes what is missing, oldest first. It publishes
code and tags only: `BC_FORK_FILES` is not set and no Codeberg host is configured. A failed pass needs no repeat by
hand; the next one completes it. The publisher never forces a push and never overwrites a commit or tag it did not
expect. **Radiance fork watch** reports when the fork is behind.

The push key is a deploy key with write access to `audiagentic/bigcherry-radiance`, stored as the Actions secret
`RADIANCE_FORK_SSH_KEY`. Only the publish job reads it, no pull request can start that job, and the key is written to a
temporary file only for a pass that pushes. The job also needs the secret `FORBIDDEN_TERMS`.

Limit: `workflow_dispatch` can start the job from any branch, and that branch's workflow file then runs with the secret,
so everyone with write access to BigCherry can use the key. To narrow it, the owner can move the secret into an Actions
environment limited to `main` and the job can name it with `environment:`.

### Default branch: by hand, once per upstream version

The deploy key cannot change repository settings. After the first release on a new upstream version has published
`bc/<new tag>`, the owner sets it as the default branch of the GitHub fork (Settings → General → Default branch, or
`gh repo edit audiagentic/bigcherry-radiance --default-branch bc/<new tag>`).

## Binaries

Binaries belong on GitHub releases. The fork gets a copy of the bundle, checksum and receipt that BigCherry's CI
built; nothing is built again. `reconcile` copies them only with `BC_FORK_FILES=1` in its environment, which the
owner switches on; without it no release page is created. A bundle that holds layouts or heat files (RSC52) gets no
page. A page stays a draft until all three files read back equal from the fork, and an existing file is never replaced. The source publisher records the bundle
name and SHA-256
when a receipt is available.

Codeberg reports a limit of 512 MB for one file and grants 1.5 GiB for release files, packages and attachments together
(checked 2026-12-24). A bundle is 271 MiB, so it could hold the newest few. That needs an access token, which does not
exist today.

- [Codeberg's storage limits](https://blog.codeberg.org/new-storage-limits-on-codeberg-what-you-need-to-know.html)
- Live file limit: `https://codeberg.org/api/v1/settings/attachment`

## Setup by the owner

GitHub needs the two Actions secrets above, which are set. In the fork: Actions off, and force-push and deletion blocked
for `main`, `bc/*`, `v*` and `bc-radiance-*`; the fork only receives.

Codeberg is deferred (owner, 27 December): upstream moves its hosting soon. Publishing there needs a key, its pinned
host key and release pages, which become a plan item of their own. Agents do not move, copy or create keys. Keys are
never printed or written to a remote address, a Git config or a log.

## Changes

A change to BC Radiance is a patch or component change in BigCherry. It reaches the fork with the next release. A new
upstream release reaches BC Radiance through a BigCherry pin bump, never by a merge in the fork.
