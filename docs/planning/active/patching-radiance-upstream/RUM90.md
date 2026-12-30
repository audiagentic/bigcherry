---
id: RUM90
order: 5
plan: patching-radiance-upstream
state: in_progress
created-at: '2026-12-29T18:29:03.544843+00:00'
breadth: ''
skill: intermediate
created-by: agent
work: M
priority: P1
---

# Builds clean up after themselves: automatic retention, trimmed builds and a size ceiling

## Description

The owner, 30 December: "Can we keep those builds under control - surely we don't need so many."

Measured on 30 December, with real disk use and not file lengths:

| Builds in the work root | Count | Size |
|---|---:|---:|
| All | 125 | 690 GiB |
| Older than 1 day | 103 | 580 GiB |
| Older than 2 days | 77 | 435 GiB |
| Older than 5 days | 26 | 128 GiB |
| Kept only because an old release record names them | 13 | 82 GiB |

Another 248 folders are empty. A finished Radiance build takes about 6.8 GiB, and about 4.5 GiB of that is object files, static libraries, test programs and test leftovers. We make about 25 builds a day, because every changed patch is a new build.

`bigcherry clean --builds` already finds and removes old builds and records each removal. (`bigcherry clean` without `--builds` looks at runs and build logs only, so it shows no candidates.) The cause of the growth is that nobody runs it: it has to be started by hand, after a comparison by hand. It also has these gaps:

- It gives file lengths, not disk use. One test leaves a 200 GiB file that takes no space, so the tool reports about 4,500 GiB.
- It does not see that a task folder links into a build. Removing such a build breaks a prepared run. 13 builds (69 GiB) are linked today; 30 more links already point at nothing.
- It keeps a build for every release record in the repository, although an installed release has its own files.
- A lock folder left by a process that ended keeps its build for ever; the oldest is from August.

## Steps

1. [x] Repair what the cleaner sees (the four gaps above), and remove empty folders.
2. [x] Run it once by hand with a two-day limit, after the lead has seen the list. Expected: about 65 builds and 390 GiB, more if the 13 release builds go too. Done 30 December: 75 builds, 430 GiB, as listed and approved.
3. [x] Trim: 12 hours after its last use a build loses what only a rebuild needs.
4. [x] Run it automatically at the start of every `bigcherry build`, with the age limit and the ceiling below.
5. [x] Update `docs/reference/build/BUILD_CACHE_GC.md`, and remove its rule to compare the list by hand.
6. [x] Write bigcherry-5's disk audit into this item as a short list: path, size, why kept. It covers the source copies and the artifacts. Deleting any of them needs the owner's yes.
7. [ ] After steps 3 to 5 have merged: check on 6 January 2027 and record the size of `builds/`. Below 200 GiB closes this item.

## Detailed Solution & Technical Design

### What keeps a build

One rule, in this order. The tool prints the reason for each build it keeps.

1. A process uses it, or its lock belongs to a process that is alive.
2. It is the build of an installed release (its install receipt). Release records in the repository no longer keep a build.
3. A plan in `docs/planning/active` names its full build id. This is how a person keeps a build: write the id in the plan. When the plan closes, the build is free. No new command and no list to maintain.
4. A folder outside `builds/` links into it, and that folder changed in the last 7 days. The compiler cache's own links (`.cc-stable`) do not count.
5. It was used in the last 48 hours. "Used" is the newest of: the build's record, the folder's time, and a `last-used` file that `bigcherry build` touches when it finds the build already made.

Everything else is removed. A build can be made again from its commit, and the compiler cache makes that cheap. Results live in the evidence documents, not in builds.

### Ceiling

Builds may take 200 GiB together. Above that the oldest builds under rule 5 go first, down to an age of 6 hours. Rules 1 to 4 always hold. If those alone exceed the ceiling, the build goes on and prints one warning with the sizes. Both limits are settings of the machine, in `environment.local.toml`, with these values as defaults.

### Trim

Remove `*.o`, `*.a`, test programs and test fixtures; keep the installed runtime, the libraries, the kernels, the engine, the build's record and its logs. Write `trimmed` into the build's record. Then `bigcherry build` treats a trimmed build as follows: it is complete for running, and it is built again (from the compiler cache) when somebody asks for its tests or components. Expected: 6.8 to about 2.3 GiB. Check first that no release or packaging step reads a removed file from an older build.

### When it runs

At the start of `bigcherry build`, before the compile and under the cleaner's own lock; a second build that finds the lock taken skips the cleaning. It never makes a build fail: an error is one warning line. It prints one line, for example "removed 4 builds (22 GiB), trimmed 6 (27 GiB); 118 GiB in 31 builds". It does not run while a measurement holds the machine; the tool's existing check for that stays.

No timer and no service: builds are what fills the disk, so builds are the right moment.

## Code Samples & Guidance

Size of a file on disk is `st_blocks * 512`, not `st_size`. For links, walk the work root and the task folders once, without entering `builds`, `sources` and the compiler cache, and only a few levels deep; on this machine that takes seconds. A folder that cannot be read keeps nothing and blocks nothing, but is named in the output.

## Files

- `tools/bigcherry/core/build_gc.py`: rules, sizes, trim.
- `tools/bigcherry/core/retention.py`: `dir_size`; the run and release functions stay.
- `tools/bigcherry/core/resources.py`: whether a lock's owner is alive (it already stores host and process).
- `tools/bigcherry/cli/workspace_cmds.py` and the build command: the automatic call.
- `docs/reference/build/BUILD_CACHE_GC.md`.

## Validation

Without cards, on a made-up work root: one build for each of the five rules is kept and says why; an old build is removed; a lock of a dead process does not keep a build; a lock on another host does; a sparse file counts with its real size; a link from a fresh folder keeps a build and a link from an old folder does not; above the ceiling the oldest go first and nothing younger than 6 hours goes; a failure in the cleaner leaves the build command's result unchanged; a trimmed build starts, and its tests are rebuilt when asked for. Nothing outside `builds/` is ever removed, also when a build contains a link that leads out.

Then once for real: list, compare with the lead, apply, and read the journal.

## Effort & Risk

Medium; about 200 lines and tests. The risk is removing a build somebody still needs. It costs one rebuild, and the plan and link rules cover the known cases. Until step 1 is done, nobody should run `--apply` without checking the links by hand.

## Standards



## Acceptance Criteria

- [ ] After a normal week of builds, `builds/` is below 200 GiB without anybody cleaning by hand.
- [ ] No build in use, installed, named in an open plan or freshly linked was removed.
- [ ] The cleaner's reported total is within 5 % of `du`.

## Notes

30 December, step 1. The targeted tests passed (69 tests and 8 subtests). The two-day read-only trial measured 688.91 GiB in 125 canonical builds, matching the same directories in du. It listed 71 candidates (408.29 GiB), protected 54 builds and found nine builds with fresh links. The full builds root occupied 697.55 GiB including unmanaged paths. No removal ran on the shared root. Review a fresh list with the lead before step 2.

**Waiting for the week of normal builds ending 6 January 2027.** On that date, record allocated GiB under `builds/`, compare canonical directories with `bigcherry clean --builds --json`, and check the journals for protected paths. Close if under 200 GiB and the reference and size checks hold. If over, separate protected and unmanaged bytes before changing any limit.

30 December, 03:52 UTC. Allocated sizes under the work root after the approved removal of the 58.80 GiB native13 conversion and the separate 55.15 GiB RSC45 IQ8R copy. Keep all four paths below. No further deletions are proposed.

| Path | GiB allocated | Why kept |
|---|---:|---|
| `sources/` | 64.20 | Build inputs with possible local edits, overlays, receipts and live links. |
| `artifacts/` | 149.51 | The fresh Flash-Next copy for RSC71 accounts for 113.59 GiB, manual run records for 31.66 GiB and RUM57-screen for 3.97 GiB. These remain with their task owners. |
| `artifacts-store/` | 21.28 | Build and campaign receipts need a separate retention decision. |
| `.ccache/` | 18.66 | Shared compiler cache used for rebuilds. |

## Dependencies

None. The disk audit adds detail to step 6 only.

## Change Log

- 2026-12-29T21:06:09.046974+00:00 (state-transition): State: pending → in_progress
- 2026-12-29T21:06:21.760235+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-30T03:49:25.882128+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-30T03:51:47.252599+00:00 (updated-by): Updated: section:steps
- 2026-12-30T03:53:18.519388+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-30T03:53:35.493849+00:00 (updated-by): Updated: section:notes
