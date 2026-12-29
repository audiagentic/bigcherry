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
The hosts are `BC_FORK_FORGE` (the new host) and `BC_FORK_GITHUB` (its mirror), written in that order. Each takes an HTTPS
address on its own host or a local path. `main` of a host may be ahead of every released pin only when it is exactly a
plain upstream release `vX.Y.Z` that descends from them; any other `main` leaves that host alone.

## Feature page

The fork holds `bigcherry/docs/BIGCHERRY_FEATURES.md`, linked from `bigcherry/README.md`: the feature page committed at
the release, with its relative links turned into links to BigCherry at that tag. A release without the page has none. It
is scanned for private text like every file the generator writes.

## The branch's front page and model pages

For a release that has `docs/public/radiance/`, that folder is what the fork shows (RUM81): its `README.md` is the whole
`README.md` of the `bc/` branch, in place of upstream's and with a link to it, and the other pages go to
`bigcherry/docs/`. The publisher runs the release's own generator on the release's own layouts and records, without the
publish job's tokens, so the figures, settings and features are filled with no one running a command, and the same
release gives the same bytes. A model with no record for its settings keeps the figures committed in the page. The pages
are scanned for private text like every file the publisher writes.

The front page has one link to upstream's documentation (`upstream-docs` in `engine.toml`) and names no page twice;
the check fails otherwise.

To write them in this repository, or check them: `python -m bigcherry feature-report --public-pages [--check]`. Which
layout stands behind which model is in `tools/bigcherry/analysis/public_pages.toml`.

A release without the folder gets upstream's README with a BigCherry section above it, and the publisher checks that
upstream's text below is unchanged. `README.md` is the one file outside `bigcherry/` that the publisher writes. `main`
and the upstream tags hold no commit of ours. Releases already on a host are never made again.

## The version branch follows main

`bc/vX.Y.Z` on both forks, for the pinned upstream version, holds a buildable BigCherry of the latest main (RUM81).
`radiance-fork-follow.yml` runs on every merge that changes what a fork shows: it generates the tree of that commit,
builds it for gfx1201, gfx1100 and gfx1030 (one runner a family, side by side) with only the fork mounted, and then adds
it to the branch (`engine-fork follow`). When only Markdown pages and `publication.json` differ from the branch tip there
is nothing new to compile and the build is skipped (`engine-fork needs-build`); a run started by hand always builds. A
failed generation or build pushes nothing. The branch only moves forward and each commit names its BigCherry
commit. A pin bump starts the next branch, which becomes the default as the newest one, and the old branch stays where
it was. Releases keep their tags and bundles; on a branch that follows main the publisher adds the tag and leaves the
branch alone.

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
| upstream Radiance, `git.stilldeadco.de/radiance/radiance-ro` | a read-only copy of the old Codeberg repository, updated by hand by its owner; Apache 2.0 | none |
| `bigcherry-radiance` on `git.stilldeadco.de/audiagentic` | the public fork: code and tags; builds fetch it first | `origin` |
| `bigcherry-radiance` on GitHub | its mirror; builds fall back to it | `github` |

Either fork can be refilled from the other: the publisher keeps no state, rebuilds the release chain from the tags any
host holds, refuses hosts that disagree on a release and pushes what a host lacks.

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

Each run first copies new upstream releases to both forks (`engine-fork sync-upstream`): the plain `v*` tags a fork
lacks, and `main` forward to the newest release that descends from it. Pre-release tags are ignored, nothing is forced,
and no pin moves. Then the publish pass compares both forks with BigCherry's releases and publishes what is missing,
oldest first: code and tags only (`BC_FORK_FILES` is not set). A failed run needs no repeat by hand; the next one
completes it. The publisher never forces a push and never overwrites a commit or tag.

Both commands take `--dry-run`, which pushes nothing and lists what would be pushed. It needs no key or token:

```
BC_FORK_ROOT=DIR BC_FORK_FORGE=https://git.stilldeadco.de/audiagentic/bigcherry-radiance \
BC_FORK_GITHUB=https://github.com/audiagentic/bigcherry-radiance.git PYTHONPATH=tools \
  python3 -m bigcherry --engine radiance engine-fork sync-upstream --dry-run
```

The write access, the Actions secrets that only the publish job reads:

| Secret | Writes | How it is used |
|---|---|---|
| `RADIANCE_HOST_TOKEN` | the new host | a git credential helper that reads it from the environment; only on `main`. Without it the new host is left out and the pass says so |
| `RADIANCE_FORK_SSH_KEY` | GitHub | a deploy key, written to a temporary file only for a pass that pushes |

The job also needs the secret `FORBIDDEN_TERMS`.

Limit: `workflow_dispatch` can start the job from any branch, and that branch's workflow file then runs with the
secrets, so everyone with write access to BigCherry can use all three write secrets. `RADIANCE_GITHUB_ADMIN_TOKEN` has
Administration write on the mirror, which also allows deleting it or changing its visibility. To narrow this, the owner
can move the secrets into an Actions environment limited to `main` and the job can name it with `environment:`.

### Default branch

Each host's default branch is its newest `bc/vX.Y.Z`. After publishing, the job sets both (`engine-fork
default-branch`, `--dry-run` to see it): the new host's with `RADIANCE_HOST_TOKEN`, GitHub's with
`RADIANCE_GITHUB_ADMIN_TOKEN`, a fine-grained token limited to `bigcherry-radiance` with Administration read and write,
given to that one call on `main`. The same call writes the About text (`[fork] about` in `engine.toml`) when it differs.
A missing, expired or refused token is a warning; the daily fork watch reads both
hosts and lists in its issue a host that is behind and the right that is missing.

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

The three Actions secrets above are set. On both forks: Actions off, and force-push and deletion blocked for `main`,
`bc/*`, `v*` and `bc-radiance-*`; a fork only receives. The owner set the rules of the new host by hand. The publish job
only reads them (`engine-fork check-protection`) and fails, after publishing, when one is missing or would refuse the
publisher's account; reading them needs admin rights on that fork. Keys and tokens are never printed or written to a remote
address, a Git config or a log, and agents do not make, move or read them.

## Changes

A change to BC Radiance is a patch or component change in BigCherry. It reaches the fork with the next release. A new
upstream release reaches BC Radiance through a BigCherry pin bump, never by a merge in the fork.
