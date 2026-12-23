# Engine fork: publishing and synchronising `bigcherry-radiance`

BigCherry's patches and components are the source of BC Radiance. The fork is a **generated publication** of the result:
upstream Radiance plus everything we add, as ordinary Git history that anyone can read, compare and build. Nobody edits
it by hand. This page describes the fork's repositories, access, and how to publish and synchronise them.

**Status.** The tool that publishes is planned
([RUM70](../../planning/active/patching-radiance-upstream/RUM70.md)); until it exists only `main` and the upstream tags
are kept up to date, by the steps below. BigCherry does not read the fork: the pin and the pin bump
([PIN_BUMP.md](PIN_BUMP.md)) fetch upstream Radiance as before.

## Repositories

| Name | Role | Remote in the fork's working copy |
|---|---|---|
| upstream Radiance (Codeberg, `StillDeadcode/radiance`) | origin of the code, Apache 2.0 | `upstream` (fetch only) |
| `bigcherry-radiance` on GitHub | first place we publish to | `origin` |
| `bigcherry-radiance` on Codeberg | published downstream fork (so BigCherry appears in Radiance's fork list) | `codeberg` |

Both hosts hold the same commits. They are not two independently developed forks.

| Branch or tag | Content |
|---|---|
| `main` | the unmodified upstream release, moved forward only, no commit of ours |
| `v*` | upstream's own tags |
| `bc/<tag>`, for example `bc/v2.12.1` | generated: the upstream tag, one commit per patch, then our libraries, components, data and build script. Created once and never changed |

`git diff v2.12.1 bc/v2.12.1` shows all our changes. Upstream's `LICENSE`, `NOTICE` and copyright headers stay as they
are.

The working copy is a full (not shallow) clone with all upstream tags.

## Remotes

- `origin` pushes to GitHub over https, using the host's existing GitHub CLI login. No token goes into a remote
  URL, a Git config or a log.
- `codeberg` pushes over SSH with a deploy key that has write access to that one repository only. SSH must verify
  the host key; never turn host-key checking off. The Codeberg ED25519 fingerprint is published at
  `docs.codeberg.org/security/ssh-fingerprint/`; compare against it before trusting a new `known_hosts` entry.
- `upstream` has a dummy push URL, so an accidental push to it fails.
- In an environment where `ssh` does not read the user's own config (for example a read-only or different home
  directory), set a repo-local `core.sshCommand` that points at your SSH config file. Keep it in that repository
  only, so it cannot affect other repositories.

## Publishing

Never force-push, never delete remote branches or tags in bulk, and never commit to the fork by hand.

**`main` and the upstream tags:**

1. Check that the working copy is clean.
2. `git fetch upstream --tags`.
3. `git merge --ff-only <tag>` on `main`. If that fails, `main` holds a commit upstream does not have: stop and find out why.
4. Push to GitHub: `git push origin main <tag>`.
5. Push to Codeberg: `git push codeberg main <tag>`.
6. Compare `git ls-remote origin` and `git ls-remote codeberg`: `main` and the tag must show the same ids.

GitHub goes first so that a failure leaves Codeberg behind rather than ahead.

**`bc/<tag>`:** only the tool creates it, from a BigCherry release, after its checks pass (RUM70).

## Changes

A change to BC Radiance is a patch or component change in BigCherry. It reaches the fork with the next publication. A new
upstream release reaches BC Radiance through a BigCherry pin bump, never by a merge in the fork.

## Checking access

A dry run (`git push --dry-run origin main`) shows GitHub access. A deploy key's write access is only proven by a
real push: push a throwaway branch (for example `access-check`) and delete it again. Do not use `main` or a tag for
this.
