# Engine fork: publishing and synchronising `bigcherry-radiance`

BigCherry is moving from reconstructing a modified Radiance engine (managed patches, native rewrites) to a thin
native Git fork of Radiance. This page describes the fork's repositories and how to publish and synchronise
them. It does not describe how BigCherry consumes the engine.

**Status.** The BigCherry pin and the pin bump ([PIN_BUMP.md](PIN_BUMP.md)) still fetch upstream Radiance exactly as
before. Switching them to the fork is a separate decision, not yet taken, and nothing in this page changes it. The
shared upstream mirror and its remotes are not touched by the fork setup.

## Repositories

| Name | Role | Remote in the fork's working copy |
|---|---|---|
| upstream Radiance (Codeberg, `StillDeadcode/radiance`) | origin of the code, Apache 2.0 | `upstream` (fetch only) |
| `bigcherry-radiance` on GitHub | primary development repository | `origin` |
| `bigcherry-radiance` on Codeberg | published downstream fork (so BigCherry appears in Radiance's fork list) | `codeberg` |

One engine codebase is published to both hosts. They are not two independently developed forks. The fork holds
upstream Radiance plus the essential BigCherry core modifications and nothing else; BigCherry stays the separate
product repository. Use upstream's own extension interfaces, architecture plugins and kernel libraries wherever
they suffice; change core only where function or best performance needs it. Keep upstream's `LICENSE`, `NOTICE`
and copyright headers intact.

The working copy is a full (not shallow) clone with all upstream tags. `main` starts as the unmodified upstream
commit, so `git diff upstream/main` shows only BigCherry's core changes.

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

All with plain Git, never force-pushing and never deleting remote branches or tags in bulk.

1. Check the working copy is clean and on the intended commit.
2. `git fetch upstream --tags`.
3. Push to the primary: `git push origin main --tags`.
4. Push to the published fork: `git push codeberg main --tags`.
5. Compare: `git ls-remote origin refs/heads/main` and `git ls-remote codeberg refs/heads/main` must show the same
   commit, and the tag lists must match.

GitHub goes first so that a failure leaves Codeberg behind rather than ahead.

## Taking upstream changes

1. `git fetch upstream --tags`; read `git log main..upstream/main`.
2. Merge or rebase upstream onto the fork's branch on a task branch, never straight onto `main`, and run the engine's
   checks.
3. Publish as above once reviewed.

Upstream changes are never merged into BigCherry production automatically. A BigCherry pin bump is its own task.

## Checking access

A dry run (`git push --dry-run origin main`) shows GitHub access. A deploy key's write access is only proven by a
real push: push a throwaway branch (for example `access-check`) and delete it again. Do not use `main` or a tag for
this.
