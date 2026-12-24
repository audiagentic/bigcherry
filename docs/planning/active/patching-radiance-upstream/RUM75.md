---
id: RUM75
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-24T08:20:40.313265+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P2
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

One PR for steps 1 to 3, one for step 4. Start after RUM73 (2.13.0) has merged.

- [ ] 1. **Move the five files** to `engines/radiance/components/moe-remote/engine/`, with rad0106's changes to them applied. Text unchanged otherwise. The build finds them through `native_build.cmake` (below), so no upstream build file is edited.
- [ ] 2. **Retire rad0106.** Three of its four edits are in those files. The fourth is in `tests/arch_fakes.h` and joins step 3.
- [ ] 3. **Test fakes** move to `engine/bc_moe_remote_fakes.h`; `arch_fakes.h` keeps one include line. `moe_remote_hook.cpp` includes the real header instead of its own copy of the tables, and the test that compares the two copies goes.
- [ ] 4. **Fewer call sites in the engine** (table below). This changes where calls are made, so it needs a card run before the merge.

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

Today the ticket kernel is started after `run_step` has prepared staged weights, updated the residency tables and entered KV streaming. After the change it is started before them, on the same stream. By reading, none of these depends on the ticket, and the ticket still comes before every kernel of the pass. Check both points in the code when implementing. If one does not hold, keep the edit in `ctx.cpp` and drop this row.

An encoder pass gets no ticket today and must get none after.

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

1. The five files equal those of the old composed tree byte for byte, apart from include lines.
2. All arch tests, `r3_moe_factory_bind_test` and the patch tests pass. Check in the log that they ran.
3. A small plugin that includes `rad_arch.h` builds against the installed headers.
4. A fork preview composes and holds the files under `bigcherry/`.

Step 4, on cards before the merge: Flash-Next with its helper, old and new in A B B A order. Same greedy text at one client, no speed loss outside the spread at 1 and 8 clients, one image request if the model takes images, and a clean stop while requests run.

## Effort & Risk

Small. Moving files changes the build identity of the engine and the helper, so both are rebuilt. The risk is in step 4 (start and stop of the hand-off), which is why it is its own PR and can be left out without losing steps 1 to 3.

## Standards



## Acceptance Criteria

1. rad0002 creates no file, and rad0106 is archived.
2. `ctx.h` and `ctx.cpp` are not edited by rad0002, or the reason is written here.
3. The tables shared by the engine and the helper plugin are defined once.
4. Greedy text and speed are unchanged on Flash-Next with its helper.

## Notes

2026-12-24 (AEDT), bigcherry-3: design by reading rad0002 on the 2.12.1 fork preview; nothing was built. Planned implementer: codex-rum64-212.

## Change Log

- 2026-12-24T08:20:40.313265+00:00 (created-by): Created by bigcherry-3
