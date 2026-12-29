---
id: RUM78
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T01:11:57.871622+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P1
work: M
---

# Publish the Radiance fork to the new host, with GitHub as its mirror

## Description

Owner, 29 December 2026: the public fork now lives at `git.stilldeadco.de/audiagentic/bigcherry-radiance` (Forgejo 15). It is the source; `github.com/audiagentic/bigcherry-radiance` stays as a mirror and either can feed the other. The fork update is scripted and triggered, as RUM70 built it for GitHub. CI and engine addresses move off Codeberg. Nothing is pushed to the new host until the owner has set up the write key.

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

1. [ ] **Publisher accepts the new host.** A second host `FORGE` beside `GITHUB` in `engine_fork_sync.py` (the unused `CODEBERG` slot and its address forms go). A host `main` that is ahead of the pin is accepted when it is exactly an upstream `v*` release that descends from the pin; it is never moved back. Today such a host is dropped as `foreign main`. Tests with local bare repositories: an empty second host is seeded from the first and the reverse, a host ahead on `main`, a foreign `main` still refused.
2. [ ] **Addresses.** `engine.toml`: `upstream` becomes radiance-ro, `fetch-url` the new fork. CI clone steps (`radiance-build`, `fork-preview`, `fork-watch`, `fork-build`, `fork-publish`, `layout-check`) try the new host and fall back to GitHub. Release records and test fixtures that are history stay. `ENGINE_FORK.md` and `PIN_BUMP.md` updated in the same PR.
3. [ ] **Upstream releases reach both forks.** A scripted step (`engine-fork sync-upstream`, dry run by default): fetch radiance-ro, check that history continues and no tag changed, push new `v*` tags and fast-forward `main` to the newest tagged release on each fork that is behind. The daily watch reports a new upstream release and a fork that is behind, on either host. It moves no pin.
4. [ ] **Triggered publish to both.** `radiance-fork-publish.yml` keeps its three triggers, adds the new host and its key from a repository secret, and pins the host key. Without the secret it publishes to GitHub as today and says that the new host was left out.
5. [ ] **Owner setup** (below).
6. [ ] **Seed.** Dry run against both hosts, read by bigcherry-3, then one real pass: the publisher copies the `bc/` branches and release tags from GitHub to the new host with the same ids. A second pass changes nothing.
7. [ ] Proof: the next release reaches both without a hand on it.

Steps 1 to 4 need no key and push nothing.

## Detailed Solution & Technical Design

**Either host can feed the other.** The publisher keeps no state: it rebuilds the release chain from whatever tags any configured host holds, refuses hosts that disagree on a release, and pushes what a host lacks. A host lost or emptied is refilled from the other. Neither host pushes to the other by itself.

**The trigger stays on GitHub.** Releases are made in `audiagentic/bigcherry`, and Actions is off in the new fork, so the publish job remains the one workflow. It needs the new host to be reachable from GitHub's runners; it answers on a public address.

**Binaries** stay on GitHub releases (`BC_FORK_FILES` is off today in any case). Releases are switched off in the new fork.

**Needed from the owner**

1. A write key for the new fork only: an SSH deploy key with write access on `audiagentic/bigcherry-radiance`, its private half stored as the Actions secret `RADIANCE_FORGE_SSH_KEY` in `audiagentic/bigcherry`. A token works too but usually reaches more than one repository. Agents do not make, move or read the key.
2. Confirm the host key to pin: ed25519 `SHA256:NgrCLnp32ilDYkbZWnRwPkyIoYWyCA/MODRQhD2RN6w` (port 22).
3. In the new fork, block force push and deletion for `main`, `bc/*`, `v*` and `bc-radiance-*`.
4. After the seed, set its default branch to `bc/v2.13.0`.
5. To know: who updates radiance-ro, and roughly when after an upstream release.

## Code Samples & Guidance



## Files

`tools/bigcherry/release/engine_fork_sync.py`, `engine_fork_watch.py`, `engines/radiance/engine.toml`, `.github/workflows/radiance-fork-*.yml`, `radiance-build.yml`, `layout-check.yml`, `tools/tests/release/`, `docs/reference/build/ENGINE_FORK.md`, `PIN_BUMP.md`.

## Validation

Tests of step 1 with two local bare repositories. A CI dry run that lists what would be pushed to the new host and changes neither. After the seed: every `bc/*` branch and `bc-radiance-*` tag has the same id on both hosts, and a second pass pushes nothing. A build from a clean work root fetches from the new host.

## Effort & Risk



## Standards



## Acceptance Criteria

- A release reaches both forks without a manual step.
- Either fork can be refilled from the other.
- No workflow or engine declaration needs Codeberg.
- A new upstream release is noticed and can reach both forks by one scripted command.

## Notes



## Change Log

- 2026-12-29T01:11:57.871622+00:00 (created-by): Created by bigcherry-2
- 2026-12-29T01:12:14.454172+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
