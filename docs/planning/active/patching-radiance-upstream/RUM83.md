---
id: RUM83
order: 6
plan: patching-radiance-upstream
state: in_progress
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

1. [x] List every reader and writer (bigcherry-5, 30 December).
2. [x] PR 1: one function that gives a source tree for a commit; the default readers use it; the version guard on the shared checkout goes; CI fills the mirror.
3. [ ] PR 2: `pin-bump`, `source pull` and `apply` work in their own checkout; old trees are cleaned; `PIN_BUMP.md` follows.

## Detailed Solution & Technical Design

Settled on 30 December from the inventory.

### One function

`source/pinned_tree.py`: `pinned_tree(engine, revision=None) -> Path`.

1. Resolve the revision to a full commit in the mirror (`ProjectContext.upstream_repo`). The default is the pin this checkout declares. Nothing is read from `vendor/` and nothing is fetched. A missing commit raises `PinMissingError` with the engine, the commit, the mirror and the command that fetches it.
2. If `<work-root>/pins/<engine>/<commit>` exists, touch it and return it.
3. Otherwise unpack `git archive` into a temporary folder beside it, make the files read-only and rename it into place. If another process was first, the rename fails: delete the own copy and return the other.

The rename is atomic, so an existing folder is always complete. No lock and no marker file.

### Decisions

| Question | Decision |
|---|---|
| Read-only | Files only. Copies for editing go through one helper that copies and makes files writable. No hard links. `apply` refuses a target below `pins/`. |
| `pinned_source.py` | Keeps its functions; the temporary copy per process is replaced by the tree. Its composition cache gets the commit in its key. |
| `require_production_vendor_pin` | Delete it with its calls in `workspace.py` and `campaign/build.py`. Builds take their source from the mirror, so where the shared checkout stands says nothing about them. |
| `patch/rebase.py` | Uses the declared pin's tree. An explicit `--root` stays as given. |
| `libr4d_rows.py` and the DS41 test | `BC_RADIANCE_SRC` still wins, as the component test passes a composed tree. Otherwise the tree of the pin, resolved when a test asks, not on import. |
| Tests without the commit | They fail and name it. CI fills the mirror in both jobs of `patch-offline-validation.yml` instead of seeding `vendor/`. |
| Tools given a path or revision | Unchanged. They ask for something else than the pin on purpose. |
| Status and doctor pages | May still describe the shared checkout, never judge the pin by it. |
| `pin-bump` | `git clone --shared --no-checkout` of the mirror into the run's folder, then the target commit. The path is stored in the run's state and reused by `--resume`. An explicit root stays possible. `ensure_vendor_at_target` then only acts on the run's own checkout. |
| Fetched commits | A shared clone needs its objects to stay in the mirror. `fetch_ref` deletes its private ref, so a later clean-up by git could drop them. Keep `refs/bigcherry/pins/<commit>` for each target. |
| Cleaning | The existing work-root cleaning removes trees that nothing has asked for in 14 days, except the declared pins. No reader tracking: no run lasts that long. |

A Radiance tree is about 220 MB.

## Code Samples & Guidance

```python
def pinned_tree(engine: str, revision: str | None = None) -> Path:
    mirror, commit = _resolve(engine, revision)          # PinMissingError when absent
    target = _pins_root(engine) / commit
    if not target.is_dir():
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=f".{commit[:12]}-", dir=target.parent))
        try:
            _unpack(mirror, commit, temp)                # git archive, then files without write permission
            temp.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        finally:
            shutil.rmtree(temp, ignore_errors=True)
    os.utime(target)
    return target
```

## Files

`tools/bigcherry/patch/pinned_source.py`, `tools/bigcherry/release/pin_bump.py`, `pin_status.py`, `tools/tests/release/`, the CI workflows that seed `vendor/`, `docs/reference/build/PIN_BUMP.md`.

## Validation

Card-free:

- Two commits side by side; eight processes asking for the same new commit at once give one complete tree; a killed unpack leaves nothing under the final name; a missing commit fails and names itself.
- With the shared checkout replaced by an empty folder, the full suite gives the same result, and the tests of the release source run. On 30 December 84 were skipped with the pin present in the mirror.
- A `pin-bump` run and a resumed one leave the shared checkout's HEAD and files unchanged.
- A linked worktree without `vendor/` and CI with only the mirror both pass.

## Effort & Risk

Medium. Risks: a reader that is missed and keeps following HEAD (step 1 and the validation run); disk use by extra trees (keyed by commit, cleaned); CI checkouts that are shallow and lack the commit.

## Standards



## Acceptance Criteria

- No test or tool result depends on where the shared vendor checkout stands.
- A pin bump on one branch changes nothing for the others.

## Notes

Step 2. Readers use the local mirror, with one read-only tree per commit. The release row checks need the production patches (including the BigCherry KV rows), so they compose once in private scratch unless BC_RADIANCE_SRC supplies that tree. In a linked worktree without vendor/, 267 focused tests and 48 subtests passed. Ten checks require built plugins or a configured component build. The concurrency test requests one commit from eight processes and the interrupted unpack test checks that a partial tree cannot be published.

## Change Log

- 2026-12-29T11:02:52.222546+00:00 (created-by): Created by bigcherry-2
- 2026-12-30T04:42:22.429209+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T04:43:09.318454+00:00 (updated-by): Updated: section:steps, section:notes
