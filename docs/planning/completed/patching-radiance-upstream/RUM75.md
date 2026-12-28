---
id: RUM75
order: 2
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-24T08:20:40.313265+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P1
work: S
---

# Remote expert hand-off (rad0002): keep our files in the moe-remote component and only the call sites in the patch

## Description

This is reduction 7 of [RUM60](RUM60.md), which asked for one owned header with all calls and one line at each site. Reading rad0002 shows that most of this is done:

| Part of rad0002 | Lines |
|---|---:|
| Five new files of our own | 940 |
| Edits in 14 upstream files (46 edits), including a fake for tests | about 100 |

The edits are short: the longest anchor is 157 characters, and most sites are one call. The bump history agrees. rad0002 changed in six bumps, but in four of them by one anchor or line. The two larger ones were a split of an upstream file (2.8.0) and a changed scheduler call (2.5.0).

So this is a small clean-up, not a redesign. It is worth doing for two reasons. Our own five files are text inside a Python patch, and rad0106 then patches three of them again. And two upstream files, `ctx.h` and `ctx.cpp`, need no edit at all.

## Steps

### What is left, in the owner's order: place 2 of 6 (28 December)

1. Steps 1 to 3 are on main (#3953).
2. Step 4 is #3964. Nothing is left.

### All steps

One PR for steps 1 to 3, one for step 4. Both after KSR08 PR 4, and not beside KSR13 step 2.

- [x] 1. **Move the five files** to `engines/radiance/components/moe-remote/engine/`, with rad0106's changes to them applied. Text unchanged otherwise. The build finds them through `native_build.cmake` (below), so no upstream build file is edited.
- [x] 2. **Retire rad0106.** Its edits are in those files and in `tests/arch_fakes.h`, which joins step 3. rad0140 also edits two of the files (`bc_moe_remote.cpp`, `bc_moe_remote_engine.h`): those edits go into the moved files, and rad0140 keeps the rest.
- [x] 3. **Test fakes** move to `engine/bc_moe_remote_fakes.h`; `arch_fakes.h` keeps one include line. `moe_remote_hook.cpp` includes the real header instead of its own copy of the tables, and the test that compares the two copies goes.
- [x] 4. **Fewer call sites in the engine** (table below). This changes where calls are made, so it needs a card run before the merge.

**Before step 1.** Wait for KSR08 PR 4 and coordinate the CMake source list with KSR13 step 2. Inventory both rad0106 and rad0140 before moving files. Both are still in serving-core. Preserve the effect of the latter on idle workers. A clean compose must demonstrate that no active edit targets a moved file. Recheck the public fork source list and helper build inputs.

### Detail of the open steps (27 December, checked against the code by codex-rum64-212)

The first PR extracts the five files from the serving composition. Include the route observer and rad0140's REMOTE_H and REMOTE edits. Keep the rest of rad0140, including the call into the ownership query. Archive rad0106, move its test fake with rad0002's, and redirect test_nck06_tp3.py to a private editable copy. Replace libr3moe's source existence gate so that r3_moe_factory_bind_test cannot silently disappear. Use explicit ticket and expert conversions with compile-time size and field offsets. An invalid or local-only admission must still clear the output ticket. Compare the composed files, installed SDK, fork preview and device code. Compose every recipe and compile moe-diag once. Update evidence, footprint and generated pages.

Keep call movement separate. Check that FileStager, LayerStager and KV setup never access the ticket, counting slot or mailbox. KV map memsets alone are safe. Skip sampler-only and encoder passes, give ticket failures their own error, and keep burst end after drain. Retain the context hooks if the ordering proof fails. Only an ordering change needs the single Flash-Next helper start with known answers and an active stop.

## Detailed Solution & Technical Design

### How the build finds the files

`native_build.cmake` is included by CMake right after upstream's `project()` line (`CMAKE_PROJECT_radiance_INCLUDE`). An include directory added there reaches every target made later: the core, the architecture plugins and the tests. The source file is added to `rad_core` in the deferred call that exists already.

Upstream installs `abi/` and `arch/common/` for people who build plugins outside the tree. `rad_arch.h` includes our header, so install our headers beside them, or such a build breaks.

### Step 4, site by site

| Site | Today | After |
|---|---|---|
| `ctx.h`, `ctx.cpp` | Four edits: the ticket is stored in the context and used inside `run_step` | None. `rank_loop` calls the ticket kernel itself, just before `run_step` |
| `issue_ahead` | Two lines, `finishing` and `try_ahead` | One: `try_ahead` answers "not now" when finishing |
| `step_loop`, start of a burst | Own call | Made by `BcMoeRemoteAdmission::step` when it returns a batch |
| `step_loop`, end of a burst | Own call after the streams are drained | **Stays.** The helper drops its waits here, so it must follow the drain |
| `run_server` | 17 lines | Two: a `drain` function in our header |
| `load_plugins` | 8 lines | One call; the size check moves to our source |
| `bc_moe_remote_of_build` | Defined in `engine_bringup.cpp` | In our source |

The blocks (`rad_block_moe_q.h`, `rad_block_hc.h`), the planner and the loader keep their edits. They are one line each, and each stands where the decision is made.

### The one ordering change

Today the ticket kernel is started after `run_step` has prepared staged weights, updated the residency tables and entered KV streaming. After the change it is started before them, on the same stream. KV streaming can queue clears of its own maps on that stream, so the order of commands does change. What must hold: nothing queued or done there reads or writes the ticket cell, the counting slot or the mailbox. By reading this holds for the residency tables, the prompt stager and the cache maps; the file and layer stagers are still to be read. If one does not hold, keep the edit in `ctx.cpp` and drop this row.

An encoder pass and a sampler-only release (`kIssueSampler`) start no ticket kernel today and must start none after. A failure needs its own log text, because `step_error()` belongs to `run_step`.

## Code Samples & Guidance

```cmake
# native_build.cmake, at the top level: before upstream adds its own directories
include_directories("${CMAKE_CURRENT_LIST_DIR}/engine")
# in bc_add_matched_worker(), after rad_core exists
target_sources(rad_core PRIVATE "${component}/engine/bc_moe_remote.cpp" "${component}/engine/bc_moe_remote_build.cpp")
```

```cpp
// core/engine.cpp, rank_loop
int s = what == kIssueSampler ? RAD_OK
      : bc_remote_admission_.before_pass(index, b->enc, r.ctx.stream()) < 0 ? RAD_E_STATE : r.ctx.run_step(b);

// BcMoeRemoteAdmission
int before_pass(int rank, int encoder, void* stream) {
    if (encoder) return 0;
    return bc_moe_remote_before_pass(gen_, rank, issued_, stream);
}

bool try_ahead(int ranks) {
    ahead_status_ = RAD_OK;
    if (finishing()) return false;
    ...as today
}
```

```cpp
// core/engine_server.cpp, run_server
if (!gen_)
    if (const int rc = bc_remote_admission_.drain(loop_status_, cfg_.served_model_name, [&] { return fail_loop(RAD_E_STATE); }); rc < 0) return rc;

// drain: today's block, in the same order
if (loop status < 0 or !finish()) return 0
deadline = now + stop_budget_ms()
if (!wait_stepper_finished(deadline)) { fault(); fatal(...) }
if (loop status < 0) return loop status
if (wait_finished(time left) < 0) return on_error()
engine_idle()
return 0
```

## Files

- `engines/radiance/components/moe-remote/`: `engine/` (new), `native_build.cmake`, `CMakeLists.txt`, `moe_remote_hook.cpp`, `moe_factory_bind_test.cpp`, `component.toml`
- `engines/radiance/patches/rad0002_moe_remote_handoff/`; `rad0106_moe_route_observer/` goes to the archive
- `tools/tests/patch/test_radiance_patch_packages.py`: reads several of these files from the composed tree

## Validation

Steps 1 to 3, no card:

1. The five files equal those of the old composed tree (all patches applied) byte for byte, apart from include lines. `kernel_code_compare.py` shows no changed kernel, so no model is started.
2. All arch tests, `r3_moe_factory_bind_test` and the patch tests pass. Check in the log that they ran: the bind test is built only where `libr3moe/CMakeLists.txt` finds `bc_moe_remote.cpp` in the engine tree, and `test_nck06_tp3.py` rewrites the fakes as text. Both must follow the move.
   Every recipe source composes, and the diagnostic build compiles once.
   `moe_remote_hook.cpp` asserts equal size and field offsets for the ticket and the expert form.
3. A small plugin that includes `rad_arch.h` builds against the installed headers.
4. A fork preview composes and holds the files under `bigcherry/`.

Step 4, on cards before the merge: one start of flashnext-4gpu with the known answers and a clean stop while requests run. Old against new only if that start looks slower.

## Effort & Risk

Small. Moving files changes the build identity of the engine and the helper, so both are rebuilt. The risk is in step 4 (start and stop of the hand-off), which is why it is its own PR and can be left out without losing steps 1 to 3.

## Standards



## Acceptance Criteria

1. rad0002 creates no file, and rad0106 is archived.
2. `ctx.h` and `ctx.cpp` are not edited by rad0002, or the reason is written here.
3. The tables shared by the engine and the helper plugin are defined once.
4. The known answers pass on Flash-Next with its helpers, and the start shows no loss of speed.

## Notes

2026-12-28: step 4 as built (#3964): 41 edits in 12 upstream files, `ctx.h` and `ctx.cpp` untouched. The file and layer stagers were read as well: they reset scheduling state and touch neither the ticket cell, the counting slot nor the mailbox, so the ordering change holds. One `flashnext-4gpu` start gave both known answers with all three helpers at work, and a stop during a streamed request left no ticket open. No timing was taken.

2026-12-27, bigcherry-3: codex-rum64-212's design for steps 1 to 4 reviewed and approved with the corrections above. Codex found the rad0140 edits and the bind test gate.

2026-12-24 (AEDT), bigcherry-3: design by reading rad0002 on the 2.12.1 fork preview; nothing was built. Planned implementer: codex-rum64-212.

## Change Log

- 2026-12-24T08:20:40.313265+00:00 (created-by): Created by bigcherry-3
- 2026-12-28T01:05:46.519900+00:00 (state-transition): State: pending → completed
