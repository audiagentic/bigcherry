---
id: RUM74
order: 10
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-24T08:16:20.821352+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# KV cache patches: move our code into the kv-cache component and leave short hooks in upstream's files

## Description

The five KV cache patches (rad0080 to rad0083, rad0132) are the largest edit of upstream's code that we carry. `core/mem/prefix.cpp` alone gains 1,081 lines and loses 193, `kvtier.cpp` 295 and 132. This item moves our code into `engines/radiance/components/kv-cache` and leaves short hooks in upstream's files. Behaviour does not change, except for one fix in step 1.

This is reduction 4 of [RUM60](../../completed/patching-radiance-upstream/RUM60.md), split off because it is several PRs. The cache method itself is designed in [RSC44](../../completed/run-serving-configuration/RSC44.md) and does not change here.

What the patched files hold today, measured on the 2.12.1 composition with all five patches applied:

| File | Our own whole functions | Lines in them | Upstream functions we edit |
|---|---:|---:|---:|
| `core/mem/prefix.cpp` | 51 | 678 | 21 |
| `core/mem/kvtier.cpp` | 12 | 86 | 10 |
| `core/sched/scheduler.cpp` | 3 | 53 | 8 |

The counts leave out most of the bodies of our nested walk classes, so more moves than the table shows. Most of the edit is whole functions that only sit in upstream's file because they are members of its class. C++ lets a member be defined in any source file, so they can live in ours without a new interface.

RUM60 proposed one observer object called by the scheduler and the tier. That is not used: these functions read and change the private index, list and block references on almost every line, so an observer would need most of the class exposed to it. Moving member definitions gives the same small patch and leaves the generated code almost unchanged.

## Steps

Start after RUM73 (2.13.0) has merged, since both change rad0082. One PR per step; each one passes the validation before the next starts.

- [x] 1. **Fix `import_entries` first**, on its own. rad0082 missed this upstream function, which takes in entries from another server (prefill and decode on separate servers). It adds entries without parent link, depth or publication number, so prefix closure does not hold for them. None of our layouts uses that mode. Add `bc_new_entry` (code below), use it in `insert` and `import_entries`, and add a test that imports a chain, removes its first entry and expects the whole chain to go.
- [x] 2. **Move our own functions** out of `prefix.cpp` and `kvtier.cpp`, with their nested walk classes, text unchanged. Declarations move to `.inc` files included by one line inside the class.
- [x] 3. **Replace whole policies by one line.** For the functions where we replace the policy (list below), our version becomes a `bc_` member in the component and upstream's function starts with a return to it. Upstream's body stays in the file, compiled and unused.
- [x] 4. **Watch what we replaced.** Extend `origins.toml` and `pin-triage` so that a bump reports each replaced upstream function whose text changed. Must be in the same PR as step 3 or before it: without it an upstream fix in a replaced function would be missed in silence.
- [x] 5. **Shorten the remaining edits** in upstream's functions until no context matches more than 400 bytes of its text. And move `next_step_held` and `any_decoding_locked` to the component.
- [x] 6. **Move our tests** out of the patches: the new test cases of rad0080 to rad0083 go into `.inc` files in the component's `tests`, included by one line at the end of `mem_test.cpp` and `sched_test.cpp`. Edits to upstream's own test cases stay in the patches.
- [x] 7. Result: `prefix.cpp` 106 lines added and 78 removed, `kvtier.cpp` 38 and 14, inside the limits of the acceptance. The five patches stay separate.

- [x] 8. **Triage a new upstream release by itself** (RUM60, reduction 9; not tied to the steps above). `radiance-mirror-sync.yml` already finds a new version tag and opens the bump issue, but nothing is checked. Add one job after it: run `pin-triage TAG --compose --json` in the build image and post the short result as a comment on that issue, with the full report as an artifact. A stop in the triage is a result, not a failed job. It changes no pin and opens no pull request. Test the comment text with a stored report; prove the job once by hand on the present tag.

### Design for steps 5 and 6 (27 December, checked against the code by codex-rum64-212)

Step 5 is a trim, not a rewrite. The size limits are met, so the edits do not become calls. 18 contexts outside the tests match more than 400 bytes of upstream's text; the seven in the notes are part of them. In 16 every changed run is shorter: split the edit at unchanged lines. For `kv-cache-kvtier-h-1` leave upstream's comment and put one line before it. For `kv-cache-prefix-cpp-14` use two edits in a row. What we delete stays in the pattern: an edit that matches only the two ends would also remove an upstream fix between them. Each context keeps at least one whole line with a name in it. Then move `next_step_held` and `any_decoding_locked`, text unchanged, under the caller's lock.

Proof for step 5: the composed files of every recipe with these patches are the same bytes, except the comment and the two moved definitions; `sched_test` runs the same cases. No cost bench and no card run.

Step 6 is a second pull request: 20 new tests in ten edits. Each group goes to one owned file, included at the same place; expanding the includes preserves the stock test bodies and names. The independent rad0143 cases precede the tier verification include. The files must be reachable from both test targets, in the lane build and in the fork.

## Detailed Solution & Technical Design

### Component files

| Component file | Holds |
|---|---|
| `engine/prefix_members.inc` | declarations of our `PrefixCache` members and walk classes, both access sections |
| `engine/prefix_entry.inc` | our fields of `PrefixCache::Entry` |
| `engine/prefix_bc.cpp` | their definitions, in `namespace rad` |
| `engine/tier_members.inc`, `engine/tier_bc.cpp` | the same for `IdleTiers` |
| `engine/scheduler_bc.cpp` | `next_step_held`, `any_decoding_locked` |

The component's `CMakeLists.txt` adds the `.cpp` files to `rad_core`. It already adds its include directory. Each file name says what it extends; no model name appears.

An `.inc` file starts with its own access label and ends with `private:`, so the hook is one line before the closing brace of the class. `Entry` gets its own include because the fields are read as `e.depth`, not through a second object.

### Which functions go which way

| Upstream function | Way |
|---|---|
| `evict_lru`, `trim_sparing` (the one with a spare set), `drop_clean`, `drop_stragglers` | replaced, step 3 |
| `IdleTiers::plan_writeback`, `IdleTiers::plan` | replaced, step 3 |
| `insert`, `import_entries` | one call to `bc_new_entry` for each new entry |
| `sweep_root` (two places), `expire` (two), `release_session` | one call each to a removal helper that also counts |
| `rebind`, `touch`, `begin_step`, `configure`, `reserve_checkpoint`, `commit_checkpoint` | one or two lines, stay |
| `clear`, `drop_offdevice` | replaced, step 3 |
| `relist`, `queue_copy`, `no_copy_coming`, `report`, `expired`, `drop_rooted`, `drop_commit` | one or two lines, stay |

`trim_sparing` changes its third parameter from `bool` to `ReclaimReason`. Keep upstream's signature so its body still compiles, and give ours the name `bc_trim_sparing`; `trim_for` calls ours.

`room_` keeps upstream's type (`std::vector<LruKey>`). rad0082 changed it to the method's `EntryValue`, which holds the same two values here. Convert at the call to the method. `configure`, `starved` and `no_copy_coming` then need no edit for it, and upstream's unused bodies compile.

### Why upstream's body stays

A one-line return at the top needs an anchor of one line, against up to 133 lines today. The body still compiles, so a renamed member upstream shows up as a build error. It never runs, so there is no second behaviour to test. The optimiser removes it. The cost is that a change inside it no longer breaks the patch. Step 4 covers that.

### The watch (step 4)

Today `origin_drift` compares a whole file between the last integrated commit and the target. Two additions:

1. A unit may list `functions`. The verdict is then on the text of those functions, not on the file. A function that is gone or no longer found once is `blocked`, not `clean`.
2. `kv-cache` has an `origins.toml` that `origin_drift` reads. It reads components through `components.load_all`, and this directory has no `component.toml`; check that first, and add one if that is the reason it would be skipped.

A `candidate` is settled as for the owned kernels: read upstream's change, take it over or record why not, then move `last-integrated`.

### Hooks and speed

`lru_push` and `lru_to_back` run once for each entry of a published or matched chain. After the move they are calls into another source file. `bc_kv_cache_cost_bench` measures this; it is the only speed risk expected. If it shows, move those two and `surplus_join`, `surplus_leave` into the `.inc` as inline functions.

## Code Samples & Guidance

The hooks in upstream's files:

```cpp
// core/mem/prefix.h, struct PrefixCache::Entry, last line
#include "engine/prefix_entry.inc"
// core/mem/prefix.h, class PrefixCache, last line
#include "engine/prefix_members.inc"

// core/mem/prefix.cpp: first line of a replaced function
int64_t PrefixCache::evict_lru(int64_t n) {
    return bc_evict_lru(n);   // BC_RUM74: upstream's body below is not used (origins.toml watches it)
```

One helper for every new entry (steps 1 and 5). Upstream has already set `blocks`, `tokens` and `used_ns`:

```cpp
// The entry joins the index: map, eviction list, tree. `counted` is how far this request was counted before.
PrefixCache::Entry& PrefixCache::bc_new_entry(const std::vector<BlockHash>& hs, int64_t b, Entry e, int64_t counted) {
    const BlockHash& h = hs[b];
    e.depth = b;
    e.gen = ++gen_;
    restore the reuse count from ghost_, as insert does today
    keep a place in orphans_ for every entry, as insert does today
    Entry& in = map_.emplace(h, std::move(e)).first->second;
    lru_push(h, in);
    if (b > 0) link(h, in, hs[b - 1]);        // nothing when the parent is not in the index
    return in;
}
```

An import can bring block `b` when its parent is missing, or bring a parent after its child. `import_entries` therefore has to decide, before it takes a block:

```
for each entry of the import, by rising block index:
    if b > 0 and the entry for hs[b - 1] is not in the index:
        give the blocks back; continue        // no lookup could reach it: prefix closure
    kv_->cache_reserved_block(...)            // as today
    bc_new_entry(hs, b, e, n_tokens_of_import) // an import is not a reuse
```

One helper for the removals in upstream's loops (step 5). The caller has checked that nothing protects the subtree:

```cpp
// Removes h and what follows it, counts one drop for the cause, returns the entries removed.
int64_t PrefixCache::bc_drop(const BlockHash& h, Entry& e, int why, int64_t* snapshots) {
    ++stats_.drop[e.in_lru ? kDropVram : kDropHost][why];
    int64_t ck = 0;
    const int64_t gone = remove_subtree(h, nullptr, &ck);   // e is gone after this
    *snapshots += ck;
    return gone;
}
```

The watch:

```toml
[[unit]]
name = "tier_plan"
upstream-path = "core/mem/kvtier.cpp"
functions = ["IdleTiers::plan_writeback", "IdleTiers::plan"]
owned-source = "engine/tier_bc.cpp"
strategy = "replaced-function"
base-commit = "<the pin when step 3 merges>"
last-integrated = "<the same>"
```

```python
def function_text(source, name):
    # definitions only: the line starts in column 0 and holds `name(`; the body ends at the next line starting with `}`
    found = all such spans
    return found            # overloads: all of them, in file order

for name in unit["functions"]:
    old, new = function_text(at_last, name), function_text(at_target, name)
    if not old or not new: state = "blocked"
    elif old != new:       state = "candidate"
```

## Files

- `engines/radiance/components/kv-cache/engine/` (new), `CMakeLists.txt`, `origins.toml`, `README.md`, `tests/`
- `engines/radiance/patches/rad0080*` to `rad0083*`, `rad0132*`
- `tools/bigcherry/release/pin_triage.py`, `tools/tests/release/test_origin_drift.py`
- `docs/design/radiance-kv-cache-methods.md`: where the code lives

## Validation

For steps 2, 3 and 5, against the build before the step:

1. **Text.** Compare the function definitions of the old composed files with those of the new composed files plus the component. Step 2: the same set with the same text. Steps 3 and 5: only the functions named in the step differ.
2. **Behaviour, no card.** `mem_test`, `sched_test`, `bc_kv_cache_trace_test` (golden files unchanged) and `bc_kv_cache_contract_test`. Check in the log that the tests ran.
3. **Cost, no card.** `bc_kv_cache_cost_bench`, old and new in turn, three times each. The new median is inside the spread of the old one.
4. **Patch checks.** `patch-lint`, a clean composition with every edit reported as applied, and a fork preview that composes to the same files.

Step 4: tests for unchanged, changed, removed and overloaded functions, and for a change elsewhere in the file (must stay `clean`).

Step 5 as a trim needs no card. Only if a later change here alters running code, once, on cards: Qwen 27B on the pair (`overlap`) and one `copy-all` layout. A cold 32K prompt, a RAM restore of it, and decode at 1 and 8 clients, old and new in A B B A order. No loss outside the spread, and the same greedy text.

## Effort & Risk

About 5 PRs. Steps 2 and 3 are the large ones; 1, 4 and 6 are small.

- **A missed upstream fix** in a replaced function. Step 4 is there for this.
- **A new upstream place that changes the list or the map** without our helpers, as `import_entries` did. The unit in `origins.toml` for `prefix.cpp` should also list the functions that contain `lru_.` or `map_.emplace` and `map_.erase`. A test that counts these uses in the composed file fails when a new one appears.
- **Merge conflicts** with any PR that edits rad0080 to rad0083. Announce the start in the team list; no other PR changes them meanwhile.
- **Name clashes**: an `.inc` in the class can hide a new upstream member of the same name. That is a build error, not a silent change.

## Standards



## Acceptance Criteria

0. A new upstream tag gets its triage report on the bump issue without a command.

1. `prefix.cpp` gains at most 150 lines and loses at most 80 over all five patches (today 1,081 and 193). `kvtier.cpp` gains at most 60 and loses at most 25 (today 295 and 132). These limits are estimates from the list above; if one cannot be met, step 7 says which edits remain and why.
2. No edit in the five patches matches more than 400 bytes of upstream's text (the pattern's escapes do not count), except in edits to upstream's own tests.
3. Golden files, greedy text and served speed are unchanged.
4. `pin-triage` names a replaced function when its upstream text changes, shown by a test.
5. An imported chain is prefix-closed.

## Notes

2026-12-24 (AEDT), bigcherry-3: design from the 2.12.1 fork preview; nothing was built. Upstream did not change `prefix.cpp`, `kvtier.cpp` or their headers between 2.12.1 and 2.13.0. The two edits that broke in 2.13.0 only tidied `Scheduler::step`, and the RUM73 port has already dropped them. So the gain is in releases that do touch the cache, and in reading and changing our own code as normal source.

rad0056 (helper rows) and rad0002 are separate: KSR11 step 5 and RUM60 reduction 7.

2026-12-25, bigcherry-1, step 2 (on 2.13.0, host-only builds, no card):

- Text: the composed `prefix.cpp` had 122 definitions; now 70 in the file and 52 in `engine/prefix_bc.cpp` and `engine/prefix_walks.inc`, the same set with the same text. `kvtier.cpp`: 58, now 46 and 12, same. The headers lose no line; they gain only the hook lines, access labels and the `.inc` header comments. Every other composed file is byte-identical.
- The walk classes went to `engine/prefix_walks.inc` and `engine/tier_walks.inc`, included by `prefix.cpp` and `kvtier.cpp`, because upstream functions edited by rad0082 still construct them (step 3 moves those users, and the walks with them).
- rad0133 (experiment kv-conversation) edited the moved code. Its changes there are now under `#ifdef BC_KV_RANKED_CUTS` in `engine/prefix_bc.cpp` (the patch defines it); its declarations and `ranked_leaf` anchor on the hook lines. The experiment composition, with the branch taken, has the same definitions as before (one comment reflowed); its contract test runs 5,453 checks, 0 failed, before and after.
- Behaviour: `mem_test` 292 cases and `sched_test` 374 cases ok, the same cases as before; `bc_kv_cache_trace_test` OK with the golden files unchanged; `bc_kv_cache_contract_test` 5,252 checks, 0 failed; before and after.
- Cost (`bc_kv_cache_cost_bench`, alternating, three each): copy-all and every overlap phase except the tier tick are inside the old spread. The overlap tier tick is about 6% higher (68.2 against 62.0-64.7 us, one core). Compiling the component's files inside upstream's translation units does not remove it (66.5 us), so it is not the calls between files; with step 3 it is inside the spread again (62.8 us). Merge step 3 right after this step.
- Patch checks: `patch-lint` passes with fewer warnings (660 against 665); a second application of the composition reports every rad0080-0083 edit already applied; the fork preview (`engine-fork generate` to a local bare repository) composes `core/mem/{prefix,kvtier}.{cpp,h}` byte-identical to the composition and carries the seven component files.

2026-12-25, bigcherry-1, steps 3 and 4 (same conditions, against step 2):

- Replaced: `PrefixCache::evict_lru`, `trim_sparing` (spare set), `drop_clean`, `drop_stragglers`, `clear`, `drop_offdevice`; `IdleTiers::plan_writeback`, `plan`. Each is a `bc_` member in `engine/prefix_bc.cpp` or `engine/tier_bc.cpp`, declared in the members `.inc`; upstream's function keeps its signature and body after one `return bc_...;` line, anchored on the signature.
- Deviations from the design. `trim_sparing` keeps upstream's `bool lossless`, and its return maps it to `ReclaimReason::Restore` or `Allocation` (the two values the callers passed), so `trim`, `trim_for` and the token overload are upstream's text again. `room_` keeps upstream's type, but ours is a separate `bc_room_` (`std::vector<EntryValue>`) rather than a conversion at the call: no copy per plan and no change to what the method is given; `reset`, `starved` and `no_copy_coming` name `bc_room_` (three one-line edits). The walk classes moved into the two `.cpp` files with their users, so `prefix.cpp` and `kvtier.cpp` no longer include walk files; rad0133's `ranked_leaf` now anchors on `evict_lru`'s signature.
- Text: the eight old definitions are the new `bc_` ones with the same text (`room_` read as `bc_room_`); each upstream function less its return line is upstream's definition; the only other definitions that differ are `trim`, `trim_for` and the token `trim_sparing` (back to upstream's) and `reset`, `starved`, `no_copy_coming` (`bc_room_`).
- Behaviour: `mem_test` 292, `sched_test` 374 (same cases), trace test OK (golden unchanged), contract test 5,252 checks 0 failed; the kv-conversation experiment's contract test 5,453 checks 0 failed.
- Cost, one core, 150 ticks, three rounds against main before step 2: every phase of overlap and copy-all inside the old spread (overlap tier tick 62.8 us against 62.0-64.7).
- Size: composed `prefix.cpp` now 106 lines added and 78 removed against upstream (1,104 and 210 before step 2), `kvtier.cpp` 38 and 14 (295 and 132), inside acceptance 1. Remaining anchors over 400 bytes in the mem files: `kv-cache-prefix-cpp-4`, `-13`, `-14`, `-import`, `kv-cache-kvtier-cpp-4`, `kv-cache-kvtier-h-1`, `-5` (step 5).
- Step 4: an `origins.toml` unit may list `functions` (verdict on their text: changed `candidate`, gone or a different count `blocked`, a change elsewhere `clean`) and a `pattern` (any other function at the target matching it is a `candidate`). `kv-cache/origins.toml` has the two replaced units and `prefix_index_writers`, every upstream function with `lru_.`, `map_.emplace` or `map_.erase`. pin-triage reads origins of the component directories named by `build.repo-paths`, so no `component.toml` was needed. All three units are `clean` at the pin. Tests: unchanged, changed, changed overload, removed, removed overload, change elsewhere, a new matching function, empty list.

2026-12-28. Steps 5 and 6 merged in #3930 and #3931. All 18 long contexts now match at most 400 bytes of upstream text. The stock composition changed only a comment and the location of two scheduler queries. Moved 20 tests into ten files tracked by the build. Both host builds passed mem_test and sched_test with identical lists of 303 and 375 cases. All 678 stock case bodies matched. The optional tier-offload experiment gained one independent histogram test. No model or GPU run was needed.

2026-12-28. Step 8 in this PR adds per-tag composition reports to the bump issues. A mock run checked two tags against two issues and the stored report tests cover composition stops. The first new tag after merge will be the first live workflow run.

## Change Log

- 2026-12-24T08:16:20.821352+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T20:22:03.345796+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-24T20:22:03.421487+00:00 (state-transition): State: pending → in_progress
- 2026-12-27T15:48:43.938108+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-27T15:50:00.892853+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-27T15:50:48.072448+00:00 (state-transition): State: in_progress → completed
- 2026-12-27T15:51:10.852751+00:00 (updated-by): Updated: section:notes
- 2026-12-30T04:56:27.704962+00:00 (updated-by): Updated: section:description
