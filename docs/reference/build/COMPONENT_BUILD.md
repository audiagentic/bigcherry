# Component builds: order, concurrency and the core budget

An engine's components (`engines/<engine>/components/<name>/component.toml`) are built from their own CMake trees by
`campaign/runtime_bundle.build_runtime`. The scheduler is `tools/bigcherry/campaign/component_scheduler.py`.

## Phases

1. **Configure** every selected component, serially, before any build starts (a configure never reads a sibling's build output).
2. **Build** them: a component starts only after the components it names in `[build] after` have been built; everything
   else may overlap.

## Declaring order: `[build] after`

```toml
[build]
after = ["libr3"]   # build libr3 completely before this component's build starts
```

Unknown names and cycles are an error when the components are loaded. Declare a dependency whenever a component's build
reads another component's build output. The graph is the authority; a mechanical guard fails the build when a component's
`build.ninja` names the build directory of a sibling that is neither declared nor reachable through what is declared.

## Partial selection (`only=`)

Selecting components also selects the components they declare in `after`, transitively; a dependency is never assumed
built. (An `after` naming something outside the set being built is an error in `components.build_order`.)

## The shared core budget

Concurrent components must not oversubscribe the host. When two or more can overlap, the driver creates one GNU
make jobserver (a FIFO under a temporary directory) holding `cores - workers` tokens (each ninja owns one implicit job), so
the whole build runs on `cores` jobs in total. `cores` is `CMAKE_BUILD_PARALLEL_LEVEL` when set, else the scheduler affinity
limited by the cgroup CPU quota (cgroup v2 `cpu.max`, v1 `cpu.cfs_quota_us`). The jobserver is announced through
`MAKEFLAGS` of the **build subprocesses only** (not configure, install or any other command), and no `-j` is passed to them.

Requirements, checked per build tree against the ninja it actually runs (its `CMAKE_MAKE_PROGRAM`, including the engine tree
used by `moe-remote`): **ninja 1.13 or later**. If any tree's ninja is older or unreadable, or the build already runs under a
jobserver (`MAKEFLAGS`/`MFLAGS` names one, so a second budget would oversubscribe), the driver prints a line starting
`bigcherry: jobserver unavailable, building the components serially: ...` naming the reason, and builds one component after another
on the calling thread exactly as before (no threads, no process groups, no prefixes).

## Output and failure

Concurrent build lines are prefixed `[component] `. The first failure in time order stops everything: nothing new starts, the
running builds' process groups are terminated (SIGTERM, SIGKILL after 10 s) and joined, and that first error is raised with a
note naming its component. SIGINT/SIGTERM to the driver cancel the same way; every build child leads its own process group so
no compiler survives, and the FIFO and its tokens are removed.

## Publishing

Build artifacts are immutable and keyed by the plan id: publishing different bytes under an existing id is refused
(`immutable artifact already exists with different bytes`). A rebuild of an unchanged plan id therefore needs the earlier build
removed first, and non-reproducible outputs cannot be republished under one id. Concurrent publishers of identical bytes are safe
(write to a temporary file, atomic replace; the check is not locked but its race only repeats identical bytes).
