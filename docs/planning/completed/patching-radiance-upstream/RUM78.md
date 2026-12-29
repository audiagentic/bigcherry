---
id: RUM78
order: 2
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T01:11:57.871622+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P1
work: M
---

# Publish the Radiance fork to the new host, with GitHub as its mirror

## Description

Owner, 29 December 2026: the public fork now lives at `git.stilldeadco.de/audiagentic/bigcherry-radiance` (Forgejo 15). It is the source; `github.com/audiagentic/bigcherry-radiance` stays as a mirror and either can feed the other. The fork update is scripted and triggered, as RUM70 built it for GitHub. CI and engine addresses move off Codeberg. Nothing is pushed to the new host until the owner has added its token.

**Owner's answers, the same day:** nothing updates the fork by itself today, so the automation does it: sync `main` and the tags from `radiance-ro` (the fork's parent) into the fork, build the `bc/` branches there, mirror to GitHub. The write access is a token, repository read and write, which the owner adds as the Actions secret `RADIANCE_HOST_TOKEN` in `audiagentic/bigcherry`. Everything is testable by a dry run before the token exists.

**Read on 29 December (public reads only).**

| | GitHub fork | New fork |
|---|---|---|
| `main` | 2.13.0 (`fdf733d9`) | 2.14.0 (`9de96b5f`), one commit on top of 2.13.0 |
| `v*` tags | to 2.13.0 | the same ids, plus `v2.14.0` |
| `bc/*`, `bc-radiance-*` | present, up to 2130.9.0 | none |
| Actions, releases | releases available | both switched off |

**No rebase is needed**: the histories are one line, and every shared tag has the same id.

The upstream copy is `git.stilldeadco.de/radiance/radiance-ro`, a read-only copy of the old Codeberg repository, updated by hand.

## Steps

1. [x] **Publisher accepts the new host.** A second host `FORGE` beside `GITHUB` in `engine_fork_sync.py` (the unused `CODEBERG` slot and its address forms go). A host `main` that is ahead of the pin is accepted when it is exactly an upstream `v*` release that descends from the pin; it is never moved back. Today such a host is dropped as `foreign main`. Tests with local bare repositories: an empty second host is seeded from the first and the reverse, a host ahead on `main`, a foreign `main` still refused.
2. [x] **Addresses.** `engine.toml`: `upstream` becomes radiance-ro, `fetch-url` the new fork. CI clone steps (`radiance-build`, `fork-preview`, `fork-watch`, `fork-build`, `fork-publish`, `layout-check`) try the new host and fall back to GitHub. Release records and test fixtures that are history stay. `engine.toml` is one of the files the runtime digest hashes (`runtime_inputs.BUILD_FILES`), so this change alters the digest once: the next release builds its runtime anew instead of reusing the last one. Releases already made are untouched. Check during the step whether any local build key also moves, and say so in the PR. `ENGINE_FORK.md` and `PIN_BUMP.md` updated in the same PR.
3. [x] **Upstream releases reach both forks by themselves.** `engine-fork sync-upstream`, with `--dry-run`: fetch radiance-ro, check that history continues and no tag changed, push the new `v*` tags and fast-forward `main` to the newest release (the highest plain `vX.Y.Z` that descends from the present `main`; pre-release tags are ignored), on the new fork first and then on GitHub. A daily job runs it before the publish pass; started by hand it is a dry run unless asked otherwise. It moves no pin and writes no branch of ours. The daily watch reports a fork that stays behind.
3b. [x] **A new upstream version is triaged by itself** (from RUM79). When the watch sees one, it also runs `pin-triage --compose` without a card and opens one issue with the result, never a duplicate. Built after triage goes on past its first failure (codex-nck13).
4. [x] **Triggered publish to both.** `radiance-fork-publish.yml` keeps its three triggers, adds the new host, which it pushes first, with the token from `RADIANCE_HOST_TOKEN`. The token is handed to git over HTTPS by a credential helper that reads the environment: never in an address, a config file or a log. The token is given only to the publish and sync job on `main` (schedule, release, dispatch), never to a `pull_request` run; a dry run on a pull request uses public reads. Without the secret the job publishes to GitHub as today, says the new host was left out, and a dry run still lists what the new host lacks from its public reads.
5. [x] **Owner setup** (below). The token is added and the branch and tag rules of the new host are set (29 December, by the owner). The publish job checks them, read only; tick when a dry run on `main` reports no problem and the seed has pushed under them.
6. [x] **Seed.** Dry run against both hosts, read by bigcherry-3, then one real pass: the publisher copies the `bc/` branches and release tags from GitHub to the new host with the same ids. A second pass changes nothing.
7. [x] Proof: the next release reaches both without a hand on it.

Steps 1 to 4 need no token and push nothing.

**Dry runs, 29 December** (local, public reads): the sync would add `v2.14.0` and move `main` on GitHub only; the first publish would copy the 12 releases `bc-radiance-2121.3.0` to `2130.9.0` to the new host, with no error and nothing skipped, and change nothing on GitHub.

**Secrets.** The repository's secret list holds `FORBIDDEN_TERMS`, `RADIANCE_FORK_SSH_KEY` (kept: GitHub's push), `RADIANCE_HOST_TOKEN` and `RELEASE_PLEASE_TOKEN`. No workflow or tool names `RADIANCE_MIRROR_SSH_KEY` or `CODEBERG_TOKEN`, and neither is in that list.

**Seeded, 29 December:** both hosts have identical branches and tags (12 releases, 56 `v*` tags). The token may not read the protection rules (403), so they are unverified.

The default branch is set by the publish job (`engine-fork default-branch`); the watch reports a host that is behind.

## Detailed Solution & Technical Design

**Either host can feed the other.** The publisher keeps no state: it rebuilds the release chain from whatever tags any configured host holds, refuses hosts that disagree on a release, and pushes what a host lacks. A host lost or emptied is refilled from the other. Neither host pushes to the other by itself.

**The trigger stays on GitHub.** Releases are made in `audiagentic/bigcherry`, and Actions is off in the new fork, so the publish job remains the one workflow. It needs the new host to be reachable from GitHub's runners; it answers on a public address.

**Default branch at a new upstream version.** The branch names stay `bc/<tag>`. After the first publish on a new version the job asks the new host, by its API, to make `bc/<tag>` the default; if the token may not change repository settings, the watch issue asks the owner to. GitHub's mirror stays a manual step, as today.

**Binaries** stay on GitHub releases (`BC_FORK_FILES` is off today in any case). Releases are switched off in the new fork.

**Needed from the owner**

1. The Actions secret `RADIANCE_HOST_TOKEN` in `audiagentic/bigcherry`, repository read and write on the new fork (owner: will add it). Agents do not make or read it. A token usually reaches every repository of its account; if the host can limit it to this one, do so.
2. Nothing for the connection: HTTPS with the host's public certificate.
3. In the new fork, block force push and deletion for `main`, `bc/*`, `v*` and `bc-radiance-*`.
4. After the seed, set its default branch to `bc/v2.13.0`.
5. To know: who updates radiance-ro. It says it is updated by hand, so the automation is only as current as that copy.

## Code Samples & Guidance



## Files

`tools/bigcherry/release/engine_fork_sync.py`, `engine_fork_watch.py`, `engines/radiance/engine.toml`, `.github/workflows/radiance-fork-*.yml`, `radiance-build.yml`, `layout-check.yml`, `tools/tests/release/`, `docs/reference/build/ENGINE_FORK.md`, `PIN_BUMP.md`.

## Validation

Tests of step 1 with two local bare repositories. A CI dry run that lists what would be pushed to the new host and changes neither. After the seed: every `bc/*` branch and `bc-radiance-*` tag has the same id on both hosts, and a second pass pushes nothing. A build from a clean work root fetches from the new host.

## Effort & Risk

Medium: one publisher change, one new sync command, workflow and address edits, and tests. Risks: a relaxed `main` check that lets a foreign commit through (held to exact upstream release tags, with a refusal test); the token leaking (only the job on `main`, a credential helper, nothing written); `radiance-ro` falling behind upstream, which this work cannot see; a runtime rebuilt once by the address change. A push to either fork is never forced, so a mistake is an added ref that the owner can delete.

## Standards



## Acceptance Criteria

- A release reaches both forks without a manual step.
- Either fork can be refilled from the other.
- No workflow or engine declaration needs Codeberg.
- A new upstream release is noticed and can reach both forks by one scripted command.

## Notes

29 December 2026, proof (steps 5 and 7): `bc-radiance-2130.10.0` was released at 04:34 UTC and publish run 52452772937, started by the release, pushed `bc/v2.13.0` and the tag to the new host and to GitHub with no hand on it. The job's rule check reported no error for `main`, `bc/*`, `v*` and `bc-radiance-*`, and both default branches are `bc/v2.13.0`. A public read the same day shows the same ids on both hosts. No step is left; closing the item is what remains.

## Change Log

- 2026-12-29T01:11:57.871622+00:00 (created-by): Created by bigcherry-2
- 2026-12-29T01:12:14.454172+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-29T10:24:20.670112+00:00 (updated-by): Updated: order=2, section:notes
- 2026-12-29T10:49:53.358004+00:00 (state-transition): State: pending → completed
