# Radiance build and serving runbook

Radiance production builds use the pinned recipes in `engines/radiance/recipes.toml`, with component binaries installed in `radiance_home`. The engine release is a **Python-free runtime**, separate from the platform tooling.

## Build for development

From a configured checkout:

```sh
PYTHONPATH=tools python3 -m bigcherry build --lane radiance:stock:linux-radiance
```

For a helper-offload build, require `bin/radiance` and `radiance_home/helpers/libbc_expert_runners.so`, which the engine loads to run the helpers; `radiance_home/bin/bc-serve` is the native process owner. Lab-side `lab-build.sh` is retained for developer builds; no shell launcher owns production serving.

## Install a verified release

Choose an **exact** `bc-radiance-X.Y.Z` tag and acquire its three assets (`bigcherryrad-PLAN.tar.gz`, `.sha256`, `.receipt.json`) from that **same tagged GitHub release**. Verify the publisher/source of the receipt; `latest` is not an immutable trust root. Use the native manager supplied with the engine:

```sh
radiance_home/bin/bc-release install --tag bc-radiance-X.Y.Z \
  --record /path/to/tag-bound.receipt.json \
  --archive /path/to/bigcherryrad-PLAN.tar.gz \
  --root /path/to/install-root --sdk /path/to/rocm-sdk
radiance_home/bin/bc-release verify --root /path/to/install-root --sdk /path/to/rocm-sdk
```

The native installer verifies tag, manifest, SDK, every runtime file digest and rollback candidates. It does not create source worktrees or use Python. See [RELEASES.md](../../build/RELEASES.md#installing-a-release) for the refusal matrix and rollback.

### Upgrade a custom RDNA3 config

If your config was copied from a bundle older than `bc-radiance-2060.8.0`,
start with the matching shipped config in the new bundle and reapply your local
settings. The old `libr3` plugin was removed, and `libr3_generic.so` was renamed
to `libgeneric_gfx11.so` without an alias. The shipped configs already use the
updated libraries. Check your revised file offline with `bc-serve explain`
using `--native-config` before starting the server.

### Upgrade configs after the 27B and RDNA2 changes

The changes below are present in the verified `bc-radiance-2090.7.6` bundle.
If you copied an older YAML, start with a shipped config in the new bundle
that matches your cards and model weights, then reapply your local overrides.
Check your revised file offline with `bc-serve explain NAME --native-config FILE --model-root DIR`
before starting the server.

- The five retired [27B presets](models/qwen3.8-27b.md#retired-presets) have
  no aliases. The Q8 config requires matching Q8 weights; changing the preset
  name alone does not migrate the old weights.
- The gfx1030 (RDNA2) helper no longer ships with `libr2.so` or
  `libr2_generic.so`. Use the new shipped helper layout, which selects
  `libr2d-bc.so` and `libr2d.so`, rather than carrying forward the old library list.

### Upgrade a custom Flash-Next config

From `bc-radiance-2090.24.0`, a file named by `x-bigcherry.handoff.heat`
also needs `x-bigcherry.handoff.heat-form`. Start with the matching YAML
from the new bundle and reapply your local overrides. Use `hot-first` for
the shipped heat files, which store inverted counts, or `counts` for raw
route counts from profiling. If you don't know how an old file was written,
use the shipped file or regenerate it rather than guessing.

Remove `queue-warm`, `cpu`, `cpu-set-auto` and `index` if they appear
under `x-bigcherry.helper`. These keys were previously ignored in native
YAML and now fail validation. Before starting the server, check the revised
file offline with `bc-serve explain NAME --native-config /path/to/config.yaml --model-root /path/to/models`.

## Start, inspect and stop

Once a start has answered its canary, `bc-serve` writes one line to stderr with what each stage read and how fast. With
`bc-serve start` it is in `owner.log` in the run directory; with `serve` it is on the terminal, or wherever stderr was sent.
For example
`bc-serve: start 55.6 s; helpers 22.8 GB in 29.2 s (0.78 GB/s); table 51.2 GB in 20.0 s (2.56 GB/s); weights 21.5 GB in 7.7 s (2.79 GB/s); rest 4.1 s`.
A helper's time is its whole expert load and helpers load at once. A stage the start did not run is left out, and a shared n-gram table
that was reused shows only its time (`table reused (0.5 s)`), since it is probed, not copied. A low rate
points at the drive (cold page cache) or the card's link; `rest` is planning, measuring and engine set-up.

Use `bc-serve` **from the current verified installation prefix**. The binary automatically chooses that prefix's `bin/radiance` and runtime home unless overridden; a release carries no layout, so set `BIGCHERRY_CONFIGS` to the layouts folders (or pass `--configs`); it refuses a mismatch or unverified/non-current prefix before spawning. Examples (replace inputs with actual installed paths and reviewed layout/model settings):

```sh
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve explain flashnext-r9700 --model-root /path/to/models
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve start flashnext-r9700 \
  --model-root /path/to/models --work-root /path/to/work-root --run-dir /path/to/run
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve status --run-dir /path/to/run --json
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve stop --run-dir /path/to/run
```

For a foreground process supervised by the caller, use `bc-serve serve CONFIG` with the same config/model/run-dir arguments. For a developer build outside an installed release, pass explicit `--configs`, `--engine-binary`, model root and run directory; that is not equivalent to a tagged release.

Obtain the exclusive `gpu` lease **before** a hardware start, measure, calibration, or benchmarking operation, and keep it through verified child exit and power restoration. Native start performs helper ordering, measured-plan admission, SDK checks, health/canary, power ownership and stop. Failure is a typed refusal, never a fallback to an old launcher.

From `bc-radiance-2060.0.8`, a successful `bc-serve stop` also waits for VRAM use
on the engine cards to fall back to its prelaunch baseline, within the measured
noise. Keep the GPU lease until `stop` completes. If a card does not release
its VRAM in time, `stop` fails and identifies the card.

The [release smoke tests](../../../evidence/2026-11-24-gate-e-runs/README.md)
record which published bundles were installed, verified, started, tested with
a short request and stopped on the 27B and Flash-Next layouts. This is not a
parity or performance test. [S15](RSC02_S15_ACCEPTANCE.md) is the archived
comparison with the retired Bash launcher.

## A config for a new host

`bc-serve init [MODEL] --work-root DIR [--model-root DIR]` writes an editable config for this host's cards. It detects
the cards by architecture, reads the configs of `--configs` or `BIGCHERRY_CONFIGS` for the model (by name or model path, e.g. `qwen27b`,
`flashnext`), keeps those whose `x-bigcherry.ranks` and `helpers` the cards satisfy (and, with `--model-root`, whose
model file exists) and, on an installed release, whose `x-bigcherry.min-release` it meets (a build that is no release
cannot check this and says so), and copies the best one to `DIR/configs/NAME.yaml`: most cards used, then the config marked
`x-bigcherry.recommended: true`, then the longest context. It prints the `bc-serve start` line to use, never overwrites
an existing file (`--name` picks another), and refuses with each candidate's reason when none fits. `--list` shows the
candidates without writing. The copy is an ordinary native config; memory sizes are still derived at start.

## Configs and quality

The packaged serving configs are one native YAML per config (`configs/NAME.yaml`; the roster is the YAML files in `layouts/radiance/production`). Use `bc-serve explain CONFIG --model-root DIR` to inspect effective intent (it reads `NAME.yaml` from the verified bundle, else from `--configs DIR`, or from `--native-config YAML`, and runs the same admission as a start, offline) and `bc-serve status` to inspect the owned run. See [SERVING_MANIFEST.md](SERVING_MANIFEST.md) for manifest semantics, [LIVE_PLACEMENT.md](LIVE_PLACEMENT.md) for heat policy, and [enhancements](ENHANCEMENTS.md) for patch validation state.

For a layout with helpers, `bc-serve explain` shows the initial expert
placement by card. Pass the same `--work-root` as the start to show its
matching stored plan. Without a stored plan, the helper rows use their
budget and the engine row is an estimate until the first measurement.
`bc-serve status` shows the held counts reported at startup and prints
`held / planned` on a card where they differ. Traffic is based on the
planned expert sets and is shown only when the heat file supplies route
counts. Layouts with no helpers show a single line.

Existing multi-rank YAML files need no change for `bc-serve`. It adds the
[exchange providers](SERVING_MANIFEST.md) automatically when both are absent.
For a direct `radiance --config` start with an explicit multi-rank kernel list, put
`libexchange_gfx11` (gfx1100) and `libexchange` (gfx1201) before the ordinary plugins for the cards in use.

For opt-in engine tracing and buffer probes, see the [managed YAML diagnostics example](../../../../layouts/radiance/README.md#engine-diagnostics).

For paired hardware experiments prefer `bigcherry ab-benchmark`; preserve the exact build/model/SDK hashes, immutable manifest, observed helper roles, quality digests, temperatures and power receipts. The RDNA2 helper tail once showed a worst-case quality penalty (RAD46, superseded by RAD08). The output-lane fix has shipped, but no KL run has measured the tail on Radiance 2.12: performance alone is not an acceptance result.
