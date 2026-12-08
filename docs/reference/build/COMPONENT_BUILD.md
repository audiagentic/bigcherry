# Component builds: order, concurrency and the core budget

An engine's components (`engines/<engine>/components/<name>/component.toml`) are built from their own CMake trees by
`campaign/runtime_bundle.build_runtime`. The scheduler is `tools/bigcherry/campaign/component_scheduler.py`.

## Phases

The mode is decided BEFORE any configure. When concurrency is impossible (one effective core, nothing independent, an inherited jobserver, or a ninja on the PATH older than 1.13) the build is main's classic sequence: for each component, configure then build, no sibling guard, no pre-inspection; the loud fallback line says why. Otherwise:

1. **Configure** every selected component, serially, before any build starts (a configure never reads a sibling's build output).
2. **Build** them: a component starts only after the components it names in `[build] after` have been built; everything
   else may overlap.

## Declaring order: `[build] after`

```toml
[build]
after = ["libr3"]   # build libr3 completely before this component's build starts
```

Unknown names and cycles are an error when the components are loaded. Declare a dependency whenever a component's build
reads another component's build output. The graph is the authority. `after` orders BUILDS only: a component's configure must not depend on a sibling's output (configure
runs first, for all components). A guard fails the build when a component's `build.ninja` names, as an absolute path, the build
directory of a sibling that is neither declared nor reachable through what is declared. It is a first defence, not proof: it does
not see relative paths, symlinks, `include`d rules or reads done by a build command at run time.

## Partial selection (`only=`)

Selecting components also selects the components they declare in `after`, transitively; a dependency is never assumed
built. (An `after` naming something outside the set being built is an error in `components.build_order`.)

## The shared core budget

Concurrent components must not oversubscribe the host. When two or more can overlap, the driver creates one GNU
make jobserver (a FIFO under a temporary directory) holding `cores - workers` tokens (each ninja owns one implicit job), so
the whole build runs on `cores` jobs in total. `cores` is `CMAKE_BUILD_PARALLEL_LEVEL` when set, else the scheduler affinity
limited by the cgroup CPU quota (cgroup v2 `cpu.max`, v1 `cpu.cfs_quota_us`/`cpu.cfs_period_us` under `/sys/fs/cgroup`). A malformed limit or a layout this reader does not recognise prints `cgroup CPU limit not understood` and uses the affinity count; other mount layouts are not parsed. The jobserver is announced through
`MAKEFLAGS` of the **build subprocesses only** (not configure, install or any other command), and no `-j` is passed to them.

Requirements, checked per build tree (a readable `CMakeCache.txt` with generator Ninja and a `CMAKE_MAKE_PROGRAM`; anything unreadable, missing or unknown for ANY component is a loud serial fallback naming it) against the ninja it actually runs (its `CMAKE_MAKE_PROGRAM`, including the engine tree
used by `moe-remote`): **ninja 1.13 or later**. If any tree's ninja is older or unreadable, or the build already runs under a
jobserver (`MAKEFLAGS`/`MFLAGS` contains `jobserver`; `CMAKE_BUILD_PARALLEL_LEVEL` is then hidden from the builds so it cannot override the parent's budget, in either the `--jobserver-auth` or older `--jobserver-fds` spelling: the build then stays serial, no `-j` is added, and the parent's budget is preserved), the driver prints a line starting
`bigcherry: jobserver unavailable, building the components serially: ...` naming the reason, and builds one component after another
on the calling thread exactly as before (no threads, no process groups, no prefixes).

## Output and failure

Concurrent build lines are prefixed `[component] `. The first failure in time order stops everything: no new build and no
compiler-crash retry starts (launching is refused once the run is cancelled), the running builds' process groups are ended (SIGTERM,
SIGKILL after 10 s whether or not the group leader exited) until every group is empty, every worker has returned, and only then is the
first error raised with a note naming its component. If that cannot be shown within the deadline `cancellation cleanup failed` is
raised and the jobserver FIFO is left in place (a worker may still use it). SIGINT/SIGTERM to the driver cancel the same way, and the
SIGTERM handler is restored on every exit. Only descendants that stay in the build's process group are covered: one that leaves it
(`setsid`) is not.

## CI

CI uses the apt ninja (older than 1.13), so CI builds components serially, with the loud fallback line, until the build image carries
ninja 1.13+. The real-ninja tests (`test_components_build_in_parallel.RealSubprocessTests`) skip where there is no such ninja; the lane
that enables the parallel path must set `BC_REQUIRE_PARALLEL_BUILD_TESTS=1`, which turns that skip into a failure (do this in the same
change as the image upgrade).

## Publishing

Build artifacts are immutable and keyed by the plan id: publishing different bytes under an existing id is refused
(`immutable artifact already exists with different bytes`). A rebuild of an unchanged plan id therefore needs the earlier build
removed first, and non-reproducible outputs cannot be republished under one id. Concurrent publishers of identical bytes are safe
(write to a temporary file, atomic replace). The existence check is not locked; two publishers of DIFFERENT bytes under one id can both pass it and the later replace wins. Not addressed here.

## Token count and success-path check

The jobserver FIFO is filled without blocking: a pipe that holds fewer tokens than asked gives a smaller budget, never a hang or a larger one. `CMAKE_BUILD_PARALLEL_LEVEL` is removed from the build children's environment. After a successful run every build's process group must be empty; a descendant that outlived its build is ended and raises an error naming the component before the jobserver is destroyed.
