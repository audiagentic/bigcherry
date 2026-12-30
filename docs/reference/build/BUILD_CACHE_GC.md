# Build cache garbage collection

The work root's build cache is `${BC_WORK_ROOT}/builds/<source-slice-id>/<build-plan-id>/`, both names
lowercase 32-character hexadecimal. `bigcherry clean --builds` lists every build as a **candidate** or **protected**,
with path, allocated bytes (including directory blocks), age in days, metadata status and the reasons. It is a dry run unless `--apply` is given.
Entries that are not content-addressed builds (logs, symlinks, odd names) are listed as protected *unclassified* and
are never removed.

## What keeps a build

The following conditions keep a build.

- **A visible process uses it** as executable, working directory, open file or memory mapping (scanned through Linux
  `/proc`). Processes of other users and of other containers cannot hold a build here and an unreadable foreign process
  does not block anything.
- **An installed release points at it** through a work root or native install receipt. Historical release
  records alone do not keep a build.
- **Its build-plan lock has a live or unknown owner**. Only a confirmed dead process on this host allows
  the cleaner to reclaim a lock during removal.
- **An active plan names the full build ID or build-plan ID** under `docs/planning/active`.
- **A recent folder links to the build or a file inside it**. The cleaner scans the work root and shared
  task folders through eight levels. It checks the containing directory's modification time against seven days
  and skips the builds, sources, compiler cache and stable compiler slots. It reports unreadable folders.
- **It is younger than `--min-age-days`** (default 1). The newest timestamp among the directory, metadata
  and `last-used` marker sets the age. Build reuse refreshes that marker. A malformed sidecar keeps the build.
- **It is among the newest `--keep-newest` builds of its recipe** (default 0: none is kept for being the newest).
- **Cleanup is blocked**: another cleanup or active work-root activity is running.

Run manifests, run records and stored serving manifests are history, not pins: an old build is reclaimable even when a
run once used it, and an unreadable or unknown manifest never blocks cleanup. What the run measured is kept in the
evidence documents and the run records, not in the build cache.

A build is also refused if it is itself a symlink or a mount point lies on its path or inside it. Symlinks, special files
and files of other filesystems *inside* a build do not matter: removal unlinks them and never follows them.

## Automatic retention

At the start of `bigcherry build`, before the build takes its runner lease, one cleaner
checks the shared build cache. Concurrent builds skip a busy cleaner. An active runner or
maintenance lock blocks cleanup. A cleanup failure prints a warning and the build continues.
Both manual and automatic cleanup use the same cleaner lock, build locks and process checks.

For builds without a live reference or other protection, the defaults are

- Remove builds unused for 48 hours.
- After 12 hours, trim object files, static archives, test executables and session fixture data.
  Keep the installed runtime, engine, shared libraries, kernels, logs and configuration.
  The build metadata records `trimmed: true`. Trimming preserves the last-use time.
  Runtime reuse still verifies the bundle. Requested test targets and component stages compile
  again, and the component test runner builds its declared targets before CTest.
- If more than 200 GiB remains after trimming, remove the oldest eligible builds first.
  Never evict a build younger than six hours automatically. When protected builds prevent
  reaching the ceiling, the summary warns and reports the remaining size.

Override the defaults in `config/environment.local.toml` with whole numbers.

```toml
[build-retention]
max-age-hours = 48
max-gib = 200
```

Use at least six hours and one GiB. Keep captures and irreplaceable inputs outside the cache.
For a comparison that still needs a particular build, put its full build or build-plan ID in
an active plan. Short IDs and links from stale task directories do not protect a build.
The journal records each trim as `trim-pending` followed by `trimmed` with the bytes reclaimed.

## Applying

```sh
bigcherry clean --builds --json
bigcherry clean --builds --min-age-days 14 --keep-newest 2
bigcherry clean --builds --apply
```

`--apply` is available only with `--builds`. For each candidate the cleaner takes the same
`resource-locks/build-<build-plan-id>.lock` that campaign builds take, checks the directory and its age again,
then scans live processes again before removing the tree. A process that started since the inventory protects its build. The removals are journalled in `${BC_WORK_ROOT}/cleanup-records/build-gc-*.jsonl`: a `pending` and a
`removed` event per build with its path, size, age and the reason it was eligible. The cleaner also removes empty content-addressed recipe directories. The source cache is inventoried read-only and never garbage-collected here, and build logs are never removed.
