# Build reference

Environment setup and build commands for bigcherry recipes and manual configuration.

See also: [TEST.md](../testing/TEST.md) — testing, tuning workflows, and coverage.

## Persistent build logs (BRBC04)

Every `bigcherry build` invocation gets an exclusive directory below the
configured work root. Supply `--run-id` or use the generated UTC timestamp
plus random suffix. Reusing an explicit ID is rejected; existing diagnostics
are never overwritten. IDs may contain letters, digits, dot, underscore
and hyphen; `unspecified` is rejected.

```text
<work-root>/
  build-logs/<run-id>/
    build.log
    summary.json
    <portable-lane-name>-<digest>/
      materialize.log
      generate.log
      configure.log
      build.log
      runtime-smoke.log
      lane.log
  build-advisories/<run-id>/advisories.json
  builds/<source-slice-id>/<build-plan-id>/build-logs/<run-id>/
    ...copy of the invocation logs and summary...
```

Stage files exist for executed stages. Stock lanes omit generation; a reused
build omits configure. `lane.log` records errors outside a scheduled stage
and the final lane exception. Configure runs inside the build worker, so its
output and exceptions also appear in that lane's `build.log`. Runtime component
configure/compile/install output belongs to the build log.

The invocation log tees existing console output. Captured child output
(including runtime-smoke stdout/stderr) and full chained worker tracebacks
are persisted without adding them to the console. Failure lines name both
the invocation log and failed stage logs. The command prints
`build: logs=<directory>`. Lab `rad_build` prints the location on stderr
and keeps stdout as the selected build directory.

`summary.json` records invocation/lane status and duration, original lane
IDs, build-plan IDs and build directories when resolved, and each executed
stage's status, duration, log path and first error diagnostic. Unresolved
identity fields are null. It is refreshed at stage/lane boundaries,
including failure, and finalized before successful build-directory copies
are made. Copies survive independent deletion of central logs.

Retention follows the current work-root cleaner's conservative policy:
`bigcherry clean --verbose` inventories each `build-logs/<run-id>` as protected
diagnostics, retained indefinitely until explicitly removed. Automatic
age-based deletion of central logs is not implemented; run cleanup remains read-only.
Copies in build directories follow those directories' retention. The
build-run-cleanup group currently provides no destructive log GC.

A `cmake --build` whose compiler dies from a signal (clang or gcc printing "unable to execute command: Segmentation
fault" or "internal compiler error: ...") is run once more: on this host such crashes are random, about 1 in 160 identical
compiles, with memory free and no ccache involvement. Only a signal crash is retried, never a compile error or an
interrupt, and never any other command. Each crash and its retry is one JSON line (unit, signal, attempt, result) in
`bigcherry-compile-retries.jsonl` in the build directory and in `<work-root>/build-compile-retries.jsonl`, whose line count over
time is the flake rate. The build-metadata file that guards reuse is not changed.

Build cache candidates and explicit deletion are documented in
[Build cache GC](BUILD_CACHE_GC.md); materialised sources remain read-only.

## Conversion-only Radiance builds

The default build scope remains the full runtime bundle. Choosing
`--binary-relative-path bin/rad-convert` alone does not change that
default. To build only conversion tools and a native plugin closure,
use the existing managed lane with an explicit converter scope:

```sh
bigcherry build --lane radiance:stock:linux-radiance \
  --build-scope converter \
  --converter-plugin architectures/<architecture> \
  --converter-plugin quantizers/libquant \
  --converter-plugin kernels/libr4d \
  --converter-plugin kernels/libavx \
  --converter-plugin kernels/libref
```

Choose the architecture, quantiser and kernel targets for the actual
checkpoint, recipe and declaration hierarchy. The scope builds
`bin/rad-convert`, `bin/rad-info` and those native CMake module targets,
plus their transitive dependencies. It verifies the requested target
type and output path from CMake's codemodel before compiling. It does
not build the default `all` target, the server, libr3/libr2, remote
workers, serving launcher or the out-of-tree providers. Native core
dependencies are still compiled. The choice is explicit rather than
a separate model/quantiser registry. For recipes needing additional
native architecture or quantiser plugins, declare them as well.

Use the reported build directory's `bin/rad-convert` with
`--home <build-dir>/radiance_home` and an explicit `--kernels`
hierarchy matching the selected providers. Run `--plan-only` and
verify the checkpoint and recipe declarations before writing a RAD.
Use the same build's `bin/rad-info` for inspection.

The existing source-slice, toolchain, options, repository-input and
component digests remain conservative; exact requested targets and
plugin kinds plus the conversion-scope marker distinguish the build-plan
identity from a full runtime. Only the selected regular plugin outputs
are allowed; all are hashed and published with the converter and inspector,
and missing/changed/extra outputs refuse reuse. Published bundle layout
has the executables at the bundle root and `radiance_home` beside them;
pass that home explicitly. Its diagnostic provenance and scope metadata
prevent using it as a serving or benchmark runtime. Runtime smoke,
non-Radiance engines, and staged release builds reject this scope.
The produced model is a separate artifact: serving still requires a
matched qualified full-runtime build and model acceptance.

## Start here: production end-to-end comparisons

Use the campaign engine and server test bench, not the manual CMake or
`llama-bench` examples below. The maintained procedure and build-role matrix
are in [TEST.md — reusable campaign build matrix](../testing/TEST.md#reusable-campaign-build-matrix-hi168).

1. Verify the intended committed revision and a clean local build-server checkout
   (an explicitly isolated worktree is also supported; never disturb another
   session's live tree).
2. Build `e2e-build-matrix` with the model/topology's inventory, promoted
   winners, and architecture. A failed admission or lane is a failed build;
   a successful stock lane does not establish BC build success.
3. Verify completed-build identities and actual compiled diagnostic flags.
   Do not add targets or edit generated inputs inside cached build trees.
4. Once compilation has stopped and the selected GPUs are idle, drive each
   managed server with `bench/run_bench.py --bench-type server-bench` in
   endpoint mode. Follow TEST.md for balancing, provenance and teardown.

Framework configuration qualification is a prerequisite build/evidence
operation, not a substitute for this production performance comparison.

Patch qualification campaigns and A/Bs on the build server run through the
queue, with a firing pre-flight: see
[Queued qualification campaigns](#queued-qualification-campaigns-and-the-firing-pre-flight).

## Environment — the build server

Host facts (address, paths, toolchain, ports, device inventory) live in
`config/environment.local.toml` (gitignored; created from
[`config/environment.example.toml`](../../../config/environment.example.toml)); `source
tools/env/bigcherry-env.sh` exports them as `$BC_*`. See
[ENVIRONMENT.md](../ENVIRONMENT.md).

**`~/bigcherry` is the live tree — a real local git clone.** Git operations
(fetch/checkout/status) over the old SMB-mounted path (below) were too slow
and unreliable over the network, so the build server builds from its own local
checkout now, not from the share. Treat it as a normal git worktree, not a
build cache: before building, `git status` must be clean and `git log -1`
must match what you expect (fetch/pull first if not); after any hands-on
edit there, commit and push before moving on.

**Artifact transfer — copy only, never git or a build target:**

```text
<win-root>\bigcherry  ==  <transfer-folder>/bigcherry
```

Still useful for copying a build artifact or doc back and forth by hand.
Do not `git` anything against this path, and do not point cmake at it for
a build-server build — use `$BC_REPO_ROOT` for that. The live checkout is the
source of truth; if a doc disagrees with it, fix the doc.

**Device indices:** 0,1 = gfx1100 (RX 7900 XTX), 2 = gfx1201 (RDNA4), 3 = gfx1030 (RDNA2)

**ROCm at `/opt/rocm`** (check `rocm-smi --showuse` before runs; a running
`llama-server` will contaminate results). cmake 3.28, ninja 1.11, python 3.12.

### SMB traps

- **Dotfiles written on the server are invisible from `J:`** — test with a
  normally-named file, not `.foo`.
- **Files created by a server-side command may be invisible from `J:` entirely.**
  Produce repo files from the Windows side. If a server-side tool generates one,
  copy it back:

  ```bash
  scp "$BC_HOST:/tmp/thing.md" docs/reference/THING.md   # run from Windows
  ```

### Compiler cache and stable compile paths

Radiance builds compile through `bc-ccache` (`tools/bigcherry/bin/bc-ccache`, named by the `bc-ccache` launcher token in
`engines/radiance/recipes.toml`). The source and build directories are content-addressed, so their names change with every
source change and would make every unit a ccache miss. The campaign worker therefore holds one of four slots for the whole
build (`<work root>/.cc-stable/slotN/{src,bld}`, symlinks to this build's directories, guarded by an OS file lock that is
released if the holder dies). The launcher rewrites those two directories to the slot's links in the compile command only;
links, RUNPATH and outputs keep the real paths. It reads `BC_CCACHE_REAL_SRC`, `BC_CCACHE_REAL_BLD`,
`BC_CCACHE_LINK_SRC` and `BC_CCACHE_LINK_BLD`, which the worker sets (never set them by hand).

A build that finds all four slots taken runs plain ccache: correct, but hits drop to the low single digits. If a build is
unexpectedly slow, check the `Hits:` line in `ccache.txt` under its build logs. A second build with a different id after a
one-line change should hit about 85%. More than four concurrent builds on one work root fall back as above.

## Queued qualification campaigns and the firing pre-flight

Run every patch qualification campaign through `tools/lab/plan-qualification/queue.sh`,
not ad hoc. The queue gives content-addressed, ccache-backed builds (stock, base,
control and subject builds are reused across patches and sessions, never rebuilt per
run), a host-exclusive activity lock plus per-GPU locks, and restartable runs
(a job whose log already ends in `CAMPAIGN_EXIT=` or `PREFLIGHT_EXIT=` is skipped).
Working files live under the work root (`${BC_REPO_ROOT}` on dev,
`runs/<run-name>.log` and `runs/<run-name>/campaign/`).

### Job file

One row per job, run in file order. Rows are plain text; `#` starts a comment.

```
[MODEL=<gguf>] [HIP=<rocm prefix>] [VIS=<devices>] [REQUIRES=<preflight-run>] <patch> <producer|-> <arch> <device> <run-name> [campaign args...]
PROFILE <patch> <arch> <device> <prefill|decode> <run-name> [args...]
PREFLIGHT <run-name> <binary|@build-run> <model> <marker-regex> [server args...]
[VIS=<gpus>] BUILD <run-name> <source:build:platform> <experiment|-> <arch-list|-> [binary]
[VIS=<gpus>] [REQUIRES=<preflight-run>] AB <run-name> <server-config.json> [ab-benchmark args...]
```

- `BUILD` builds the explicit lane (e.g. `bigcherry:stock:linux-multi` for HIP, or
  `vulkan-stock:vulkan-stock:vulkan-linux` for Vulkan) plus the named `[experiment.*]` from
  `config/recipes.toml` (`-` = no experiment). HIP rows pass an `arch-list` (e.g.
  `gfx1100,gfx1201,gfx1030`); Vulkan rows pass `-` (c061 Vulkan shaders are not specialised by
  AMDGPU targets; device architecture and ICD are runtime evidence). The optional `binary`
  (default `bin/llama-server`, e.g. `bin/llama-bench`) is built in the same tree; the row records
  `BUILD_BINARY=<path>` in its log. Vulkan device selection at run time is
  `GGML_VK_VISIBLE_DEVICES`; the ICD is chosen with `VK_DRIVER_FILES`.
- `AB` runs `bigcherry ab-benchmark --server-config` (balanced, order-rotated, 2-3 arms;
  `--pairs` a multiple of arm-count factorial). Any `"@<build-run>"` string in the
  config is replaced with that BUILD row's binary, so configs never hard-code build
  hashes. Arms may set dispatch/tuning and AllReduce env (`GGML_CUDA_ALLREDUCE`,
  `GGML_CUDA_AR_*`); topology (`HIP_VISIBLE_DEVICES`) belongs to the shared block.
- `VIS=` selects the GPU set a BUILD/AB/PREFLIGHT row locks (and a preflight runs on);
  default `0,1`. Every row holds the host-exclusive lock, so builds never overlap a
  timed run.
- Worked examples: `tools/lab/native-vs-patched/queue-27b-remaining.sh` (dual XTX) and
  `queue-27b-3gpu.sh` (XTX x2 + R9700).

- `MODEL=` and `HIP=` override `BC_MODEL` and `BC_HIP_PATH` for that row. Set
  `BC_HIP_PATH` (dev: `${BC_VAULT_ROOT}/tmp/bc-rocm`) and `BC_MODEL` before starting.
- Producer arguments: `--producer-input control_model=<gguf>` (the model that must
  NOT fire the patch), `--producer-corpus <jsonl>`, `--common-patches <id>` for
  prerequisite patches.
- Multi-GPU models (the 27B Q8_0 does not fit one 24 GB card) use the multi-GPU
  producer pattern: no single device, `ROCR_VISIBLE_DEVICES` unset, `-sm tensor`.
- Timed campaign sessions are serialized; PROFILE rows fan out first. Sessions
  need a cooldown gap (PA35): back-to-back sessions can show GPU clock instability.

Start it detached and read the log:

```
cd ${BC_DEV_ROOT}/projects/bigcherry/workspaces/main
nohup bash tools/lab/plan-qualification/queue.sh jobs.txt > ~/bc-runs/batch.log 2>&1 &
tail -f ~/bc-runs/batch.log        # start/done lines per job; ends "queue completed ..."
```

A worked example that builds and runs a 12-job batch is
`tools/lab/native-vs-patched/queue-gfx1100-batch.sh`.

### Prove the patch fires before timing it

A "flat" result is uninterpretable unless the patch's code path is shown to have run
on that model. Every patch needs, before any timed run:

1. the **target model and configuration that can fire it** (the contract-defined
   positive model; a control model that does not fire it);
2. a **marker** printed under `BIGCHERRY_PATCH_TRACE=1`
   (`BIGCHERRY_PATCH_HIT patch=<id> path=<name>`);
3. a **pre-flight** showing the marker at least once on that model.

Queue it, and block the campaign on it:

```
PREFLIGHT pf-1206-4b /path/to/llama-server /path/to/model.gguf patch=1206_rd13
REQUIRES=pf-1206-4b MODEL=<gguf> 1206_rd13_mul_mat_add_view_fusion 1206_rd13_mul_mat_add_view_fusion/rd13 gfx1100 0 t-1206-s1 --producer-input control_model=<control gguf>
```

A row with `REQUIRES=<run>` is refused (`blocked campaign ...`, counted as a failure)
unless that preflight logged `PREFLIGHT_EXIT=0`. For a one-off check outside a
queue, run `tools/lab/native-vs-patched/preflight-fire.sh BINARY MODEL PATTERN
[server args]` directly: it takes the same locks, so it waits for a running
campaign rather than disturbing it. `activation-check.sh` (same arguments) is the
lock-free primitive underneath; use it only when nothing else holds the GPUs.

Known firing constraints (verify against the patch before planning a run):

| Patch | Fires when | Notes |
|---|---|---|
| 1241 rd33 | Q8_0, `ne1==1` decode, RDNA3 | MTP verify batches (ncols>1) stay stock |
| 1245 gp11 | MTP verify width 6 (`n_max=5`), Q8_0 | cannot fire at `n_max=4`; has no trace marker yet |
| 1206 rd13 | dense + GDN models | contract positive model is the 4B |
| 1263 prbe41 | single GPU only | aborts under `-sm tensor` (meta-backend assert) |
| 1254 nro05 | GDN MoE + MTP | needs `--common-patches 1253_nro04_gfx1100_bf16_chunked_gdn` |

Producers still decide activation themselves after their timed lanes; moving that
check ahead of the timed lanes is tracked in PVPS15. Until then, the queue-level
`PREFLIGHT` / `REQUIRES=` gate is the required guard.

Rules: bench scripts live under `tools/lab/<topic>/` in the repo (never `/tmp` on
the build server), do not edit a script while the queue is executing it, and do not
start builds or extra jobs on a host that is mid-campaign.

## Sources — the normal way to build

`$BC` = `$BC_REPO_ROOT` on the build server.

A **source** (`[source.<name>]` in `recipes.toml`) names one complete patch composition: an upstream ref, an overlay flag, and the exact `patch-set`(s) it applies. Builds and platforms are a separate, orthogonal axis, composed per-lane.

### Axis table

| Axis | Meaning | Scope | Examples |
|------|---------|-------|----------|
| **Source** | One exact, curated patch composition | Global; names a row in `[source.*]` | `llama-native`, `bigcherry-serving-base`, `bigcherry` |
| **Build** | A cmake variant set | Named independently, composed per-lane | `record` (measures signatures), `tune` (tunes candidates), `replay` (applies winners) |
| **Platform** | GPU target(s) and compile flags | Named independently, composed per-lane | `linux-multi` (3 GPUs on the build server), `windows-gfx1100` (workstation) |
| **Patch state** | Patch acceptance status | Per-patch metadata, informational only under v2 | `validated`, `untested`, `rejected` |

A source's `patch-sets` list is exact and curated -- there is no groups/states predicate filtering axis to override; a source either names a patch-set or it doesn't.

### Repinning

```bash
cd $BC/tools && python3 -m bigcherry --engine llamacpp repin [--ref <ref>]
```

Rewrites `recipes.toml`'s top-level `pinned = "..."` line in place, leaving comments intact (omit `--ref` to query for the newest upstream release). Sources with `ref = "pinned"` (the default) now build from the new ref; sources naming an explicit ref remain frozen and do not move. This lets you keep a historical source around for comparison without the file bloating.

**Note:** `--source` (below) selects *which patches get applied to the shared checkout* — it's the real, current flag on `audit`/`apply`/`patches`. `build` itself doesn't take it -- it moved to the campaign engine's isolated, content-addressed per-lane sources, where each lane names its exact patch set directly rather than mutating one shared checkout.

### Patch state semantics

- **`validated`** — Measured, proven correct against the baseline (native).
- **`rejected`** — Measured or reviewed, rejected (too risky, no benefit, etc.).
- **`untested`** — New or awaiting measurement.

Under v2, patch state is informational metadata on the patch itself, not a selection filter -- a source's `patch-sets` list is the sole, exact determinant of what it applies. Whether a patch *applies* is what `patchset.py`'s anchors already verify on every build.

### Tree-state-key mechanics

A selection's effective tree state is a 16-character hex digest of the ref, the resolved `patch_set_id`, and the overlay digest (when the source has `overlay = true`). This fingerprint covers *only what changes the source tree* — builds, platforms, and variant-sets are cmake arguments and generated output, excluded deliberately so back-to-back builds don't flip the tree unnecessarily.

**Why it matters:** the 3-source default set (`llama-native` + `bigcherry-serving-base` + `bigcherry`) resolves to 3 distinct tree states as of the PA31 cutover -- `llama-native` is unpatched, `bigcherry-serving-base` applies serving-core+upstream-fixes, and `bigcherry` additionally applies validated-enhancements -- relevant to `apply`/`patches`, which still share one mutable checkout across sources. `build` (below) does not use this mechanism at all: each lane materialises its own isolated, content-addressed source, so there is no shared tree to reset.

### The bootstrap dependency chain

Applies to `[build.<name>]` entries in `config/recipes.toml`, selected via `build --lane SOURCE:BUILD:PLATFORM` or `--profile <name>` -- `needs` there is the literal, authoritative list; the summary below is illustrative, not exhaustive.

- **`stock`/`control`** — Just the dispatch layer, no tuning. Prerequisite for measuring (`record`).
- **`record`** — Measures signatures a real workload exercises. Produces `inventory.json` (via `bigcherry inventory record`).
- **`tune`** (`needs = ["inventory"]`) — Measures candidates against the workload. Produces `.measurements.jsonl`.
- **`replay`** (`needs = ["inventory", "promoted-winners"]`) — Compiles the replay layer. Loads winners from a promoted/exported dispatch cache (see [TEST.md](../testing/TEST.md)'s "Getting winners onto the hot path").

### Normal workflow

Run `patch-lint` and `patch-rebase-check --source <name>` before taking the `build` lease, so a patch that cannot be built is found before it holds the slot.

```bash
# 1. Verify the tree (audit + apply) -- shared-checkout patch selection
cd $BC/tools && python3 -m bigcherry --engine llamacpp audit
python3 -m bigcherry apply --source bigcherry

# 2. Build via the campaign engine (canonical v2 -- isolated per-lane sources)
python3 -m bigcherry build --lane bigcherry:record:linux-multi
# ...or a named profile from config/recipes.toml's [campaign.<name>]:
python3 -m bigcherry build --profile standard
# --all is shorthand for --profile standard

# 3. View what patches a source would use (apply/patches only, not build)
python3 -m bigcherry --engine llamacpp patches --source bigcherry
```

See `build --help` for the full current flag set (`--lane`/`--profile`/`--all`, `--inventory`/`--winners`, `--model`/`--hip-visible-devices` for real runtime-smoke validation, `--binary-relative-path` to select which binary a lane publishes as its primary artifact, e.g. `bin/llama-server` for a real server build vs the `bin/llama-bench` default). `--source`/`--variant-set`/`--force`/`--target` are NOT valid `build` flags -- argparse rejects them outright (exit 2); `--source` selects patches for `apply`/`patches` against the one shared checkout, a different axis from `build`'s isolated per-lane sources.

### Building for a specific GPU architecture

`--arch` overrides each lane's platform targets (it must be a non-empty
subset of them). `platform.linux-multi` declares all three cards, so a
single-architecture build is:

```bash
python3 -m bigcherry build --lane bigcherry:control:linux-multi --arch gfx1201
```

Each architecture gets its own `build_plan_id` and its own cached build tree,
so switching between them does not rebuild the others. Binaries land at:

```
~/.cache/bigcherry/builds/<source_slice_id>/<build_plan_id>/bin/
```

The `build` command prints `build_plan_id=` on success -- that is how you find
the binaries it just produced.

Note `build.control` produces `llama-bench` and the shared libraries but NOT
`llama-server`; a lane needing the server must say so via
`--binary-relative-path bin/llama-server`.

### The patch-qualification profile (3 arms, PA29 cutover)

`[campaign.standard]` varies the BUILD variant -- it is the autotune
record/tune/replay pipeline. `[campaign.patch-qualification]` varies the patch
COMPOSITION instead, which is the axis a patch is actually judged on:

| arm | source | carries the patch | answers |
|---|---|---|---|
| 1 | `llama-native` | no | what everything is ultimately measured against |
| 2 | `bigcherry-tuning` | no | control for the isolated A/B; vs arm 1, our framework's own cost |
| 3 | `bigcherry-tuning` | yes | the patch's ISOLATED effect |

PA29 cutover (GPT design review req_964ec5fc21c14848): `build.control`
requires `0110_campaign_tune_record_build`'s plumbing, which only
`bigcherry-tuning` composes among the semantic sources -- and
`bigcherry-tuning` deliberately excludes `validated-enhancements`. The old
arm 4 ("the patch IN SITU, on top of everything already shipped", source
`bigcherry`) can therefore no longer be expressed under `build.control`
without silently dropping `validated-enhancements` from what it measures,
so it was removed from the checked-in profile rather than left pointing at
a composition its own name no longer implies (see `config/recipes.toml`'s
own PA29 comment on `[campaign.patch-qualification]`). A real in-situ
release-comparison arm needs a source that composes serving-core +
campaign-support + upstream-fixes + validated-enhancements together, which
does not exist yet -- tracked as follow-up work, not silently reintroduced
here.

```bash
python3 -m bigcherry build --profile patch-qualification --arch gfx1100
```

Arms 2 and 3 share one `source:build:platform` and differ ONLY by the
experiment. That is deliberate -- it is the pair that gives the isolated
comparison its meaning -- and it is why a campaign lane may declare its own
`experiment`:

```toml
{ source = "bigcherry-tuning", build = "control", platform = "linux-multi" },
{ source = "bigcherry-tuning", build = "control", platform = "linux-multi", experiment = "rd19-only" },
```

A request-level `--experiment` applies to EVERY lane, so it cannot express a
profile whose baselines must stay unpatched. A lane's own `experiment` wins
over the request-level one; lanes declaring none still inherit it. Lane ids
fold in the experiment, so the patched/unpatched pair does not collide with
the duplicate-lane check.

Swap the experiment name per patch under test; the rest of the profile is
invariant. An experiment name that does not exist is rejected at config load
rather than silently planning an arm identical to its baseline.

### Benchmarking a built lane

`llama-bench` has no `-c/--ctx-size`. Context depth is `-d/--n-depth`, which
prefills the KV cache to that depth before generating -- so a "48k context"
measurement is `-d 49152`:

```bash
B=~/.cache/bigcherry/builds/<slice>/<build_plan_id>/bin
export ROCR_VISIBLE_DEVICES=<card> HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$B
$B/llama-bench -m <model.gguf> -p 512 -n 128 -d 49152 -ctk q8_0 -ctv q8_0 -r 2
```

**Use identical settings on every card.** A 9B Q6_K is 7.7GB and 48k of f16 KV
is roughly 6.9GB, which is marginal in gfx1030's 16GiB; `q8_0` KV fits
everywhere with headroom. Tuning KV per card would make a cross-architecture
comparison meaningless, because KV quantisation changes the work being
measured. Fix one setting that fits the smallest card and use it on all of
them.

### Which build to measure on: the diagnostics split

A performance number and an activation proof must come from **two different
builds of the same revision**. Do not mix them.

| build | `GGML_HIP_DISPATCH_DIAGNOSTICS` | use it for |
|---|---|---|
| `replay` (what ships) | `OFF` (default) | **all performance numbers** |
| `replay-diagnostic`, or any `DIAGNOSTICS=ON` build | `ON` | activation evidence, hit rates, counters |

`GGML_HIP_DISPATCH_DIAGNOSTICS=OFF` is not "diagnostics quiet" -- the code is
not compiled at all. `dispatch_counters_enabled()` and
`native_select_timing_enabled()` return compile-time `false`, so every guarded
block is dead code the optimiser deletes, and the per-launch coverage counters
(two atomic RMWs per dispatch, ~382,000 in one measured bench run) are
`#ifdef`-ed out of their call sites. Setting a report path cannot switch them
back on.

`GGML_HIP_AUTOTUNE` or `GGML_HIP_AUTOTUNE_RECORD` imply diagnostics ON, because
tuning and recording need the counters to function. So a `tune` or `record`
lane is never a performance-measurement build.

Never use a timing from the diagnostics build as production performance, and never take activation
evidence from the production build -- the first is not what ships, and the
second cannot report anything.
Retain diagnostic observations with their own cell/build identity. They are
not same-cell production activation evidence. A linked companion protocol
must verify source/generated-input/cache/workload parity and explicitly
state the inference it supports; an arbitrary diagnostic run cannot admit
a production replay performance claim. See TEST.md for the remaining HI168
admission work.

### Device selection: the two-selector trap

`ROCR_VISIBLE_DEVICES` filters the device list FIRST, then
`HIP_VISIBLE_DEVICES` indexes **into that filtered list**. So setting both to
the same non-zero index selects *nothing*:

```bash
# WRONG -- asks for index 2 of a one-item list; selects no device
export ROCR_VISIBLE_DEVICES=2 HIP_VISIBLE_DEVICES=2

# RIGHT -- ROCR picks the card, HIP indexes within what survived
export ROCR_VISIBLE_DEVICES=2 HIP_VISIBLE_DEVICES=0
```

This is recorded as VA22 and it has since recurred, which is why it is
repeated here rather than left in a plan item.

**What makes it dangerous is the failure mode, not the mistake.** A ROCm init
failure does not stop llama.cpp: it falls back to CPU and still prints a
well-formed results table labelled backend `ROCm`. Measured on real hardware
2026-09-05, same binary, same model, same command:

```
failed to initialize ROCm: no ROCm-capable device is detected
| qwen35 9B Q6_K | ROCm | pp512 |   43.70 ± 0.06 |     <- CPU
| qwen35 9B Q6_K | ROCm | pp512 | 3160.50 ± 31.80 |     <- GPU
```

72x wrong, and the CPU run reported the *tighter* variance. The only signal
was one line of stderr above the table.

**Always confirm the positive init line before believing any number:**

```
ggml_cuda_init: found 1 ROCm devices (Total VRAM: 32624 MiB):
  Device 0: AMD Radeon Graphics, gfx1201 (0x1201), ...
```

The campaign path enforces this automatically
(`experiment/attestation.py`, VA25); a hand-run `llama-bench` does not, so
check it yourself. Note llama-**server** does not emit that line at all --
even with `-v` -- so server lanes need different attestation (VA25 step 4).

### Card inventory (build server)

| device | arch | VRAM | notes |
|---|---|---|---|
| 0, 1 | gfx1100 | 24560 MiB each | 2x RX 7900 XTX; the only multi-GPU pair |
| 2 | gfx1201 | 32624 MiB | Radeon AI PRO R9700 |
| 3 | gfx1030 | 16368 MiB | RX 6900 XT; smallest, so it bounds model+KV choice |

gfx1030's 16 GiB is the binding constraint for any cross-architecture
comparison: a 27B Q8_0 (29GB) cannot run there at all, which is why
`tierB-qwen9b-q6k` (7.7GB) exists in `config/models.toml` as the model held
constant while architecture varies.

## CPU smoke: llama.cpp with no GPU (MEN15)

`python -m bigcherry --engine llamacpp smoke-cpu --build <build dir> [--model-root <dir>] [--out <dir>]` serves a tiny
GGUF from `llama-server` with `-ngl 0 --device none` and the HIP/ROCR/CUDA device variables empty, so it runs while the
GPUs are busy. It checks the model's sha256, waits for `/health`, asks `/completion` for three 16-token greedy
completions twice (temperature 0, fixed seed, `cache_prompt` off), requires non-empty and identical text, stops the
server through `/shutdown`, fails if the log shows `ggml_cuda_init: found N ROCm devices`, a `Device N:` line or layers
offloaded to a GPU, and writes `cpu-smoke.json` (wall time, start-up time, peak RSS from `/proc` on Linux) and
`server.log` under `--out` (default `<work>/cpu-smoke/llamacpp`). The model comes from `[smoke.cpu]` in
`engines/llamacpp/engine.toml` (path relative to the model root: `--model-root`, then `$BC_MODEL_ROOT`, then the
host's model-root). Its `sha256` is a PLACEHOLDER until a tiny GGUF (about 15 to 150M parameters) is pinned; the
runner refuses a non-hex digest. `pin-bump` runs it as its first runtime gate (`PIN_BUMP.md`).

## Two gaps to know about

These apply to the **manual build cycle** below (standalone `generate` + raw cmake against `$BC`'s one shared checkout) -- `bigcherry build --lane`/`--profile` (the campaign engine) runs its own `generate` stage automatically per lane and does not have this gap.

1. **Manual `build` does not call `generate`** — it assumes the cmake options already exist. The first `generate --variant-set X` must run before `build` uses that variant-set, or cmake will reject the missing signature file. The separation lets you generate once (deterministic, ~1 min) and reuse across multiple compile variants.

2. **`replay-slim` needs `--winners`** — the slim catalog selects only the variants that a tuning run chose. You must run `generate --variant-set replay-slim --inventory ... --winners <measurements>` *before* building replay-slim, or the catalog will be empty and replay will fall back to native silently.

## Manual build cycle

One-off builds outside a source. `$BC` = `$BC_REPO_ROOT` on the build server.

### Linux — all three GPUs

**Vendored ROCm toolchains.** The same `vendor/rocm/<version>/` convention
described in the Windows section below applies here — `tools/rocm-env.sh`
works unchanged on the build server. Two versions are already vendored under `$BC`:
`7.2.4` (copied from `/opt/rocm-7.2.4`, currently `/opt/rocm`'s target) and
`7.14` (copied from `/opt/rocm7140/rocm/core-7.14`, the version the older
manual-build snippets below reference). Select one before building:

```bash
cd $BC
source tools/rocm-env.sh --list
source tools/rocm-env.sh 7.2.4   # sets ROCM_PATH, HIP_PATH, prepends PATH
```

Then substitute `$HIP_PATH/llvm/bin/clang{,++}` for the hardcoded
`/opt/rocm/llvm/bin/clang{,++}` paths below if you want a non-default
version. System-wide `/opt/rocm*` still works unmodified if you don't
`source` a vendored version first.

```bash
cd $BC/tools
python3 -m bigcherry --engine llamacpp audit
python3 -m bigcherry apply --source bigcherry
python3 -m bigcherry generate --variant-set workload-max --inventory <inv.json>

cmake -S $BC/vendor/llama.cpp -B ~/bc-build-multi -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
  -DGGML_HIP_AUTOTUNE=ON -DGGML_HIP_AUTOTUNE_VARIANT_SET=workload-max \
  -DGGML_HIP_AUTOTUNE_SIGNATURE_FILE=$BC/artifacts/mtp-inventory.json \
  -DAMDGPU_TARGETS="gfx1100;gfx1201;gfx1030" -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++

cmake --build ~/bc-build-multi -j
```

**`-DGGML_HIP_RCCL=ON` is not optional for anything multi-GPU.** Without it a
`-sm tensor` run falls back to butterfly allreduce, which sits on the critical
path of every layer and costs **1.5–1.7× end-to-end**. The only symptom is one
line among hundreds:

```text
internal AllReduce init failed (n_devices != 2?); falling back to meta-backend butterfly
```

`workload-max` *requires* `GGML_HIP_AUTOTUNE_SIGNATURE_FILE`; CMake rejects the
combination without it. Useful targets: `ggml-hip` (fastest way to find a compile
error), `test-backend-ops`, `llama-bench`, `llama-server`.

### Windows — workstation's 7900 GRE (gfx1100)

**Vendored ROCm toolchains.** Multiple ROCm versions can live side-by-side
under `vendor/rocm/<version>/` (gitignored — never committed, ~3GB each).
Each is a straight copy of an AMD ROCm for Windows install tree, e.g.:

```powershell
robocopy 'C:\Program Files\AMD\ROCm\7.1' 'vendor\rocm\7.1' /E /MT:16
```

Select one for the current shell with `tools/rocm-env.ps1` (PowerShell) or
`tools/rocm-env.sh` (bash) — must be **dot-sourced/sourced**, not run, so the
env vars apply to your shell rather than a child process:

```powershell
. tools\rocm-env.ps1 -List     # see what's vendored
. tools\rocm-env.ps1 7.1       # sets ROCM_PATH, HIP_PATH, prepends PATH
```

```bash
source tools/rocm-env.sh --list
source tools/rocm-env.sh 7.1
```

This sets `ROCM_PATH`/`HIP_PATH` (the same variables
`tools/bigcherry/build/toolchain.py` captures for build-identity records), so any
recipe or manual `cmake` invocation below that references `$env:HIP_PATH`
picks up the selected vendored version. A system-wide ROCm install (e.g.
`C:\Program Files\AMD\ROCm\7.1`) still works unmodified if you'd rather not
vendor a copy — the two are interchangeable, just point `HIP_PATH` at
whichever tree you want.

```powershell
$env:PATH = 'C:\Program Files\AMD\ROCm\7.14\bin;' + $env:PATH
$env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.14'
cmake -S 'J:/development/llmhosts/bigcherry/vendor/llama.cpp' -B 'C:/bcw' -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_AUTOTUNE=ON `
  -DGGML_HIP_AUTOTUNE_VARIANT_SET=workload-max `
  -DGGML_HIP_AUTOTUNE_SIGNATURE_FILE='J:/development/llmhosts/bigcherry/artifacts/mtp-inventory.json' `
  -DAMDGPU_TARGETS=gfx1100 -DLLAMA_BUILD_TESTS=ON `
  -DCMAKE_C_COMPILER="$env:HIP_PATH\bin\clang.exe" `
  -DCMAKE_CXX_COMPILER="$env:HIP_PATH\bin\clang++.exe"
cmake --build C:/bcw --target test-backend-ops -j
```

- **Use a short build directory (`<short-build-dir>`).** Anything under the scratchpad path
  exceeds the 250-character Windows object-path limit.
- **Put ROCm's `bin` on `PATH` when *running*, not only when building.** Without
  it the exe dies with `0xC0000135` (DLL not found), which looks like a crash.

### Building from git-bash on Windows

`tools/rocm-env.sh` sourced from git-bash can resolve `HIP_PATH` to a
backslash-containing Windows path (e.g. from a system-wide install ahead of
the vendored one) rather than the vendored `vendor/rocm/<version>` tree.
Passed straight into `cmake -D...`, a trailing-backslash-before-slash path
like `C:\Program Files\AMD\ROCm\7.1\/bin/...` can produce a genuinely broken
generated `CMakeRCCompiler.cmake` (`Invalid character escape '\P'`) rather
than a normal "file not found". Two independent gotchas worth knowing before
chasing a git-bash+cmake path error as something else:

1. **No resource compiler by default.** `CMAKE_RC_COMPILER` is unset unless
   you pass it; the vendored ROCm/LLVM toolchain bundles `llvm-rc.exe`, so
   `-DCMAKE_RC_COMPILER="$ROCM/bin/llvm-rc.exe"` (forward slashes) is the fix.
2. **Prefer forward-slash paths built from `pwd`** (e.g.
   `ROCM=$(pwd)/vendor/rocm/7.1`) over whatever `tools/rocm-env.sh` resolves
   `HIP_PATH` to, and set `HIP_PATH`/`ROCM_PATH`/`CMAKE_PREFIX_PATH` to that
   same value explicitly rather than trusting the sourced script's export —
   `find_package(hip)` needs `CMAKE_PREFIX_PATH` (or the `HIP_PATH`
   environment variable, not just a `-D` cache var) to locate
   `hip-config.cmake`.

Confirmed working end to end (2026-08-23, this exact machine): configure and
build `test-backend-ops`/`ggml-hip` against `vendor/rocm/7.1` and the local
AMD Radeon RX 7900 GRE (gfx1100), then run a real tuning sweep
(`GGML_HIP_DISPATCH_MODE=tune`) against it. Do not assume no compiler/GPU is
available in this environment without checking this section and
`vendor/rocm/` first.

## Known dependency/toolchain gaps

Anything vendored under `vendor/rocm/<version>/` is a straight copy of a
ROCm install and covers the compiler, HIP/hipBLAS/hipBLASLt *runtime*
libraries, and headers — everything a normal `GGML_HIP=ON` build needs. It
does **not** cover every ROCm-adjacent tool some tuning/experiment work
wants:

- **hipBLASLt offline-tuning client (`hipblaslt-bench`)** — not present in
  either the Windows HIP SDK vendored copy or the build server's `hipblaslt`/
  `hipblaslt-dev` apt packages (confirmed directly, 2026-08-23: the library
  and headers are there, the client binary is not, and there is no separate
  apt package for it). It has to be built from the `ROCm/hipBLASLt` GitHub
  source with `-DBUILD_CLIENTS=ON`, which additionally pulls in Tensile — a
  real, scoped, but substantially larger build than the library itself. See
  RD87 for the concrete next step when someone picks that up.

If you hit a similar "the runtime library is vendored but the CLI/dev tool
isn't" gap for some other ROCm component, add it to this list rather than
rediscovering it — the point of this section is to save the next person (or
session) the investigation.
