---
id: RUM83
order: 2
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T11:02:52.222546+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P1
work: M
---

# One read-only source copy per pin, so no branch can move the source others build and test against

## Description

`vendor/radiance` (and `vendor/llama.cpp`) is one checkout in the primary checkout, shared by every worktree and agent. `pin-bump` moves it from a branch. Anything that reads its working tree or HEAD then sees another branch's source.

29 December 2026: the 2.14.0 bump moved it while main pinned 2.13.0, and the patch tests on main failed (1 failure, 8 errors). #4070 made the `pinned_source` helpers read the declared pin. Two gaps stay: release tests read libr4d sources from the shared working tree, so they can pass against the wrong version, and `pin-bump` still moves the checkout.

## Steps

1. [ ] List every reader and every writer of the vendor checkouts (tests, tools, lab scripts, CI, the lab host).
2. [ ] One resolver: given an engine and a commit, a read-only source tree for that commit under the work root, made once from the mirror and keyed by the commit id. The default commit is the declared pin.
3. [ ] Readers take their tree from the resolver. A missing commit is an error, never a skip or a fall back to HEAD.
4. [ ] `pin-bump` and patch work use their own tree for the new revision and leave the shared checkout where it is.
5. [ ] Remove unused trees with the existing work-root cleaning.

## Detailed Solution & Technical Design

Plan only for now (lead, 29 December). The design is settled after step 1; `patch/pinned_source.py` is where the declared pin is read today.

## Code Samples & Guidance



## Files

`tools/bigcherry/patch/pinned_source.py`, `tools/bigcherry/release/pin_bump.py`, `pin_status.py`, `tools/tests/release/`, the CI workflows that seed `vendor/`, `docs/reference/build/PIN_BUMP.md`.

## Validation

With the shared checkout at another version, the full card-free suite gives the same result. A `pin-bump` run in a worktree leaves the shared checkout's HEAD unchanged. A test that needs a commit that is not there fails and names it.

## Effort & Risk

Medium. Risks: a reader that is missed and keeps following HEAD (step 1 and the validation run); disk use by extra trees (keyed by commit, cleaned); CI checkouts that are shallow and lack the commit.

## Standards



## Acceptance Criteria

- No test or tool result depends on where the shared vendor checkout stands.
- A pin bump on one branch changes nothing for the others.

## Notes

## Change Log

- 2026-12-29T11:02:52.222546+00:00 (created-by): Created by bigcherry-2
