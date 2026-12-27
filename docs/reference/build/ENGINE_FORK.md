# Engine fork: `bigcherry-radiance` on GitHub and Codeberg

BigCherry's patches and components are the source of BC Radiance. The fork is a **generated publication** of each
release: upstream Radiance plus everything we add, as ordinary Git history that anyone can read, compare and build.
Nobody edits it, and once the publisher runs, nobody publishes it by hand.

**Status.** [RUM70](../../planning/active/patching-radiance-upstream/RUM70.md) provides source generation and
one-pass Git reconciliation and a standalone build. Asset transfer and the service are separate steps.
The [pin bump](PIN_BUMP.md) still uses upstream Radiance.

## Standalone build

From a new generated fork checkout, run `bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build`.
Use the release build image for the matching compiler, SDK and FFmpeg headers. Set
`CC=gcc-14`, `CXX=g++-14` and optionally `CMAKE_BUILD_PARALLEL_LEVEL`. Use a fresh
output directory per release. The default upstream target is gfx1201. The
`--targets` option overrides it. Each component retains its declared devices.

The engine lives in `../build/bin`. Set `RADIANCE_HOME` to the absolute path of
`../build/radiance_home`, which includes the worker, libraries and serving tools.
Supply local layouts and heat files. Run integration tests in BigCherry.

The **Radiance fork build** workflow checks that the published source still builds. It is a manual check
of about 100 minutes and not part of a release. Dispatch it with the `bc-radiance-X.Y.Z` tag when
`bigcherry/build.sh`, the generator or the upstream tag has changed. It requires a publication with a bundle checksum.
The compiler sees only the fork and a fresh output directory. The comparison
step checks programs and libraries against the release archive and compares
device code with `kernel_code_compare.py`. Successful checks are cached by the SHA-256 checksums
of the bundle and generated build script. Earlier tags remain immutable.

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

The source fork omits operational layouts and heat files, including generated presets,
layout snapshots and the install test archive. Supply your own configs. Run the layout
integration tests in BigCherry, where those fixtures are available.

Exit 0 means success or another pass already holds the lock. Status exits 2 for missing refs.
A failed check or host error exits 1. The tool runs once. It never waits for another pass.
An eligible release awaiting its bundle holds later releases until its bundle arrives or it
reaches 24 hours. Drafts and releases without fork settings do not hold the queue.
A generation check failure reports its reason and exits 1 on that pass. Once a later release
records the skipped tag, subsequent runs list it under `skipped` without changing the exit code.

If a host joins later it copies existing release objects, including annotated tags.
Codeberg SSH key selection and pinned known_hosts configuration remain open in RUM70.
Leave that host disabled until those settings are in place.

## Feature page

The fork holds `bigcherry/docs/BIGCHERRY_FEATURES.md`, linked from `bigcherry/README.md`: the feature page committed at
the release, with its relative links turned into links to BigCherry at that tag. A release without the page has none. It
is scanned for private text like every file the generator writes.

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
| upstream Radiance (Codeberg, `StillDeadcode/radiance`) | origin of the code, Apache 2.0 | `upstream` (fetch only) |
| `bigcherry-radiance` on GitHub | published copy, with the binaries of every release | `origin` |
| `bigcherry-radiance` on Codeberg | published copy, so BigCherry appears in Radiance's fork list; links to the binaries | `codeberg` |

Both hosts hold the same commits.

| Branch, tag or page | Content |
|---|---|
| `main` | the unmodified upstream release we are pinned to; moves forward only, no commit of ours |
| `v*` | upstream's own tags |
| `bc/<tag>`, for example `bc/v2.12.1` | generated: our newest release on that upstream version. One new commit for each BC release, never forced |
| `bc-radiance-<version>` | generated tag for each BC release, same name as in BigCherry |
| GitHub release of each such tag, from the first release without layouts | notes, and BigCherry's own runtime bundle, checksum and receipt |

`git diff v2.12.1 bc/v2.12.1` shows all our changes, and `git log --first-parent bc/v2.12.1` our releases. Upstream's
`LICENSE`, `NOTICE` and copyright headers stay as they are.

## How it is published

A service in the development container, `radiance-fork`, runs a pass every 10 minutes. Each pass compares both hosts with
BigCherry's releases and publishes what is missing, oldest first: code and tags to both, files to GitHub. A release is
taken up when its runtime bundle is attached, or after 24 hours without one. A failed or missed pass needs no repeat by
hand; the next one completes it.

The publisher never forces a push and never overwrites a commit or tag it did not expect. When something needs a
decision, the issue "Radiance fork is behind" in BigCherry says what and why, and the team gets one message. A CI
workflow without keys watches both public hosts as well, so a stopped service is noticed.

The service can be stopped and started in the dashboard. `bigcherry --engine radiance engine-fork status` prints what each
host holds.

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

GitHub is published first and needs only items 2 and 3, without the key. Codeberg starts when item 1 is done.

Needed once:

| # | What | Why |
|---|---|---|
| 1 | Put a Codeberg deploy key with write access into the host's secrets folder, beside the GitHub token, and mount it read-only as `/run/secrets/codeberg_deploy_key` (owner: the service's user, mode 0600). Prefer a new key; then remove the old one from Codeberg and from the container's home folder | today's key lies in the home folder. It survives a rebuild there, but every agent process can read it |
| 2 | Recreate the development container with that mount and the service switched on | the container cannot do this itself |
| 3 | On both hosts: Actions off, and force-push and deletion blocked for `main`, `bc/*`, `v*` and `bc-radiance-*` | the fork only receives; mistakes cannot rewrite it |

Optional:

| What | Gain |
|---|---|
| A Codeberg access token limited to this repository, with write access | release pages on Codeberg, with the files of the newest three releases |
| A GitHub token limited to the fork, for this service only | the present token can write to more than the fork |

Agents do not move, copy or create keys. Keys are never printed, or written to a remote address, a Git config or a log.
SSH must verify Codeberg's host key; the fingerprint is published at `docs.codeberg.org/security/ssh-fingerprint/`. Never
turn that check off. If a key is revoked, that host stops moving, the issue names it, and the other host is not affected.

## Changes

A change to BC Radiance is a patch or component change in BigCherry. It reaches the fork with the next release. A new
upstream release reaches BC Radiance through a BigCherry pin bump, never by a merge in the fork.

## Until the publisher runs

Only `main` and upstream tags, from a full clone with the remotes above:

1. Check that the clone is clean, then `git fetch upstream --tags`.
2. `git merge --ff-only <tag>` on `main`. If that fails, `main` holds a commit upstream does not have: stop and find out why.
3. `git push origin main <tag>`, then `git push codeberg main <tag>`.
4. Compare `git ls-remote origin` and `git ls-remote codeberg`: `main` and the tag must show the same ids.

GitHub uses the existing GitHub CLI login. Codeberg uses SSH with the deploy key; where `ssh` does not read the user's own
config, a `core.sshCommand` set in that clone only points to it. Never force-push, delete remote branches or tags, or commit
to the fork.
