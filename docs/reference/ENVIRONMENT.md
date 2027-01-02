# Environment reference

Machine-specific facts live in `config/environment.local.toml` (gitignored; created from
[`config/environment.example.toml`](../../config/environment.example.toml)).
Documentation names a **role**; the config resolves it to a host.

## Why

A hostname, share path, home directory or address written into a document makes it describe one person's machine
rather than the procedure, and moving to another host then means editing many files instead of one config.

## Roles

| role | what it is |
|---|---|
| **build server** | the multi-GPU AMD host that owns every real GPU measurement: builds, tune campaigns, profiling, end-to-end benchmarks |

Prose should say "the build server". Commands should use `$BC_HOST` or the
ssh alias, never a literal address. The host is named by its key in the config
(`default-host`, `[host.<name>]`); a second host is another `[host.<name>]` table.

## Using it

Device lists, SDK versions and paths shown on this page are examples. What a host needs is in
[serving host prerequisites](serving-host-prerequisites.md); what it has is in its local config.

```bash
source tools/env/bigcherry-env.sh              # default host
source tools/env/bigcherry-env.sh dev          # a named host
```

Exports:

| variable | meaning |
|---|---|
| `BC_HOST` | ssh alias (prefer the alias to any address) |
| `BC_REPO_ROOT` | the live git checkout builds run from; also the default base for relative SDK roots |
| `BC_WORK_ROOT` | the single root of BigCherry's working storage; `builds/` (content-addressed), `runs/`, `worktrees/`, `toolchains/`, `remote-runs/` and `upstream/` are fixed subfolders |
| `BC_MODEL_ROOT` | gguf model root |
| `BC_BENCH_HARNESS` | the documented `run_bench.py` server-bench harness |
| `BC_TEST_PORT` | port for tests, benchmarks and ad-hoc servers |
| `BC_PRODUCTION_PORT` | the production service port (must never be used by a test) |
| `BC_DEVICES` | `index:arch` pairs, e.g. `0:gfx1100 1:gfx1100 2:gfx1201 3:gfx1030` |

Any of the `BC_*_ROOT` variables can be overridden by setting it in the process
environment or in the `[env]` table of the local config; otherwise it comes from
the host's keys above.

## ROCm

There is no default ROCm install. Every build names one: a platform (`engines/*/recipes.toml`,
`config/recipes.toml`) sets `stack = "<name>"`, the stack names an SDK version (`sdk = "7.2"` in
`config/recipes.toml`), and the host's `rocm-sdks` table maps that version to a root:

```toml
[host.dev.rocm-sdks]
"7.2"  = "/opt/rocm-7.2.4"
"10.1" = "vendor/rocm/10.1.0rc2"   # a relative root is resolved against repo-root
```

A platform without a `stack` is a configuration error, and so is a stack whose SDK is not in the table. Map a version
to its versioned directory, not to the `/opt/rocm` symlink. A platform's compilers are written under `${SDK_ROOT}`, the
root of its stack's SDK. Adding or removing an SDK is an edit to the `rocm-sdks` table; no recipe changes.

An engine whose own CMake searches for ROCm (radiance: `hipcc`, the HIP
compiler, `amdhip64`, `hsa-runtime64`, with `HINTS /opt/rocm` ahead of
`$ROCM_PATH`) declares those lookups in its `engine.toml` as
`[build] rocm-paths`, each a path under an SDK root. A build passes every one
explicitly from the platform's named SDK (symlinks resolved). It fails before configure when the SDK is not
installed, when its `.info/version` is not the version the stack names, or when it lacks a declared path; it never
falls back to `/opt/rocm`. The stack, root, `.info/version` and a content digest of the files taken from the SDK
(compiler, hipcc, HIP and HSA runtime) are part of the build's `build_plan_id`, so builds against two SDKs, one SDK
before and after an in-place upgrade, or one SDK with a replaced library never share a build directory.

CI: `.github/docker/radiance-build/Dockerfile` installs `ARG ROCM_VERSION` at `/opt/rocm-<version>`; that version must
match the SDK of the stack the CI lane (`platform.linux-radiance`) names and the example host's `rocm-sdks` entry, or
the CI SDK check (`.github/scripts/ci_sdk_identity.py`, run by `tools/tests/build/test_rocm_sdk_explicit.py`) fails.

The real clang driver lives under `<root>/llvm/bin`. `/opt/rocm` ships
`amdclang` and `amdclang++` there, and the compile check looks for `llvm/bin`
first. No shim is needed.

## Two facts worth keeping in the config, not in prose

**Ports.** `BC_PRODUCTION_PORT` (8080) belongs to the production inference
service. A benchmark that binds it takes production down; a tuner that assumes
it will fail to start. This is not hypothetical — a tune campaign died at its
first stage on exactly that collision. The engine bench takes its port from
`test-port` unless `--port` is given, and it refuses the production port.

**Devices.** The index is the HIP/ROCR visible-devices ordinal that `--devices`
and `*_VISIBLE_DEVICES` take. Two `gfx1100` cards at index 0 and 1, one
`gfx1201`, one `gfx1030` — and the smallest card's VRAM is what constrains any
cross-architecture comparison, because changing model or KV quantisation per
card changes the work being measured.

## Running the unit tests in the agent container

The container mounts `/tmp` with `noexec`. Some offline tests compile and run binaries or load shared objects in temporary directories, so they need an executable temp filesystem.

The pytest session hook in `conftest.py` at the repository root checks this automatically when `BC_WORK_ROOT` is configured. If the configured system temp directory does not allow execution, the hook creates one private `$BC_WORK_ROOT/test-tmp/pin-bump-tests-*` directory, records a `.bigcherry-pytest-session.json` marker containing PID/host/start time, and redirects the session's `TMPDIR` and `tempfile.tempdir`. On normal pytest completion **or a normal test failure**, teardown restores the original settings and deletes only that session's owned directory. Replaced paths and unsafe mount conditions are refused instead of recursively deleted.

A hard process termination such as `SIGKILL` cannot execute pytest teardown; such directories remain identifiable through the marker for **manual, report-only orphan review**. Do not delete unmatched directories by age or wildcard.

For deterministic offline runs in a new worktree, use the version-controlled environment example and an executable, task-owned temp directory. For example, with `BC_WORK_ROOT` configured:

    mkdir -p "$BC_WORK_ROOT/tmp/test-run" && BIGCHERRY_ENVIRONMENT=config/environment.example.toml TMPDIR="$BC_WORK_ROOT/tmp/test-run" PYTHONPATH=tools python3 -m pytest tools/tests/core tools/tests/release tools/tests/patch

Alternatively, omit the explicit `TMPDIR` and allow the pytest fallback to detect a non-executable system temp. The explicit directory must exist on an executable filesystem. CI runners may not have the `noexec` restriction.

## Not the same as `[[trees]]`

`config/recipes.toml`'s `[[trees]]` models repo **checkouts** — name, path,
required, role, expected tooling revision. It carries no address, model root,
toolchain or device inventory. The two are orthogonal: one host can hold
several trees, and a tree's path means nothing without the host it lives on.
The `dev` tree's path is the host's `BC_REPO_ROOT`.

## Migration status

`docs/reference` contains no hostname, IP address, home directory, share path,
or superseded variable name (`BC_REPO`, `BC_ROCM`, `BC_CACHE`, `BC_SHARE`,
`BC_HOME`, `BC_ADDRESS`, `BC_BENCH_PORT`, `BC_ROCM_SHIM`, `BIGCHERRY_ROCM_*`,
`sdk-root`). Verified by grep. Prose names the role; commands use `$BC_*`.

Historical records in `docs/planning`, `docs/archive` and `docs/releases` describe
what was done at the time. Host facts in them have been replaced with the same
placeholders, and the scanner (`python3 -m bigcherry.forbidden_terms --all`)
reports none in `docs/`.
