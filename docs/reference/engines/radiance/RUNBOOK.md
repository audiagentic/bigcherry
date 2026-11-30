# Radiance build and serving runbook

Radiance production builds use the pinned recipes in `engines/radiance/recipes.toml`, with component binaries installed in `radiance_home`. The engine release is a **Python-free runtime**, separate from the platform tooling.

## Build for development

From a configured checkout:

```sh
PYTHONPATH=tools python3 -m bigcherry build --lane radiance:stock:linux-radiance
```

For a helper-offload build, require `bin/radiance` and `radiance_home/helpers/r3_moe_worker`; `radiance_home/bin/bc-serve` is the native process owner. Lab-side `lab-build.sh` is retained for developer builds; no shell launcher owns production serving.

## Install a verified release

Choose an **exact** `bc-radiance-X.Y.Z` tag and acquire its three assets (`bigcherryrad-PLAN.tar.gz`, `.sha256`, `.receipt.json`) from that **same tagged GitHub release**. Verify the publisher/source of the receipt; `latest` is not an immutable trust root. Use the native manager supplied with the engine:

```sh
radiance_home/bin/bc-release install --tag bc-radiance-X.Y.Z \
  --record /path/to/tag-bound.receipt.json \
  --archive /path/to/bigcherryrad-PLAN.tar.gz \
  --root /path/to/install-root --sdk /path/to/rocm-sdk
radiance_home/bin/bc-release verify --root /path/to/install-root --sdk /path/to/rocm-sdk
radiance_home/bin/bc-release verify --root /path/to/install-root --sdk /path/to/rocm-sdk
```

The native installer verifies tag, manifest, SDK, every runtime file digest and rollback candidates. It does not create source worktrees or use Python. See [RELEASES.md](../../build/RELEASES.md#installing-a-release) for the refusal matrix and rollback.

## Start, inspect and stop

Use `bc-serve` **from the current verified installation prefix**. The binary automatically chooses that prefix's `configs/`, `bin/radiance` and runtime home unless overridden; it refuses a mismatch or unverified/non-current prefix before spawning. Examples (replace inputs with actual installed paths and reviewed site/model settings):

```sh
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve explain flashnext-r9700 --model-root /path/to/models
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve start flashnext-r9700 \
  --site /path/to/site.toml --model-root /path/to/models --work-root /path/to/work-root --run-dir /path/to/run
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve status --run-dir /path/to/run --json
/path/to/install-root/releases/bc-radiance-X.Y.Z/radiance_home/bin/bc-serve stop --run-dir /path/to/run
```

For a foreground process supervised by the caller, use `bc-serve serve CONFIG` with the same config/site/model/run-dir arguments. For a developer build outside an installed release, pass explicit `--configs`, `--engine-binary`, site, model root and run directory; that is not equivalent to a tagged release.

Obtain the exclusive `gpu` lease **before** a hardware start, measure, calibration, or benchmarking operation, and keep it through verified child exit and power restoration. Native start performs helper ordering, measured-plan admission, SDK checks, health/canary, power ownership and stop. Failure is a typed refusal, never a fallback to an old launcher. Full dense/helper hardware parity remains blocked on [S15](RSC02_S15_ACCEPTANCE.md).

## A config for a new host

`bc-serve init [MODEL] --work-root DIR [--model-root DIR]` writes an editable config for this host's cards. It detects
the cards by architecture, reads the release's shipped configs for the model (by name or model path, e.g. `qwen27b`,
`flashnext`), keeps those whose `x-bigcherry.ranks` and `helpers` the cards satisfy (and, with `--model-root`, whose
model file exists), and copies the best one to `DIR/configs/NAME.yaml`: most cards used, then the config marked
`x-bigcherry.recommended: true`, then the longest context. It prints the `bc-serve start` line to use, never overwrites
an existing file (`--name` picks another), and refuses with each candidate's reason when none fits. `--list` shows the
candidates without writing. The copy is an ordinary native config; memory sizes are still derived at start.

## Configs and quality

The packaged serving configs are one native YAML per config (`configs/NAME.yaml`; the roster is the YAML files in `engines/radiance/configs`). Use `bc-serve explain CONFIG --model-root DIR` to inspect effective intent (it reads `NAME.yaml` from the verified bundle, else from `--configs DIR`, or from `--native-config YAML`, and runs the same admission as a start, offline) and `bc-serve status` to inspect the owned run. See [SERVING_MANIFEST.md](SERVING_MANIFEST.md) for manifest semantics, [LIVE_PLACEMENT.md](LIVE_PLACEMENT.md) for heat policy, and [enhancements](ENHANCEMENTS.md) for patch validation state.

For paired hardware experiments prefer `bigcherry ab-benchmark`; preserve the exact build/model/SDK hashes, immutable manifest, observed helper roles, quality digests, temperatures and power receipts. The RDNA2 helper tail has a documented worst-case quality penalty (RAD46); performance alone is not an acceptance result.

## One long, growing conversation (three-card Qwen3.8-27B q8)

What was measured on engine v2.3.0 with a copy of `qwen27b-tp3-long-q8` raised to `max-model-len: 524288`. The shipped config stays at 262144; nothing here is shipped. Each case was run once or a few times and is not a guarantee. Positions past 262144 are outside the model's training context and answer quality there was not measured.

- **Reuse while it grows.** From 22K to 520K tokens in 164 turns, no turn re-read the whole history and 98.7% of prompt tokens came from the cache. A turn recomputes the new text, the whole previous reply and a little more. The wait for the first token grows with length (median about 1.5 s below 64K, 4.5 s near 512K) because each recomputed token costs more ([evidence](../../../evidence/2026-11-29-rsc21-growing-session-baseline/)).
- **Pauses.** `prefix-cache-ttl` defaults to 3600 s and the config does not set it. A conversation paused longer than that loses its reuse and the next turn re-reads everything (shown with a 60 s setting). `0` turns expiry off (still reused after a 90 s pause). A real overnight pause was not run: the owner replaced it with short-timer simulations (`docs/evidence/2026-11-30-rsc21-short-resume`). A conversation pushed out of VRAM by other long prompts is recomputed in full on the shipped config, where the host tier is off.
- **Other long requests.** Expiry off does not reserve anything for a paused conversation. The cache holds about 939K tokens, fewer than two conversations of 524288. After ten other prompts of 106K-235K tokens, a paused 72K conversation reused nothing (33 s to its first token); its following turn reused again (same evidence).
- **While another reply is being written.** In one run with nine prompts of 106K-136K tokens arriving beside a reply, that reply slowed from about 142 to about 12 tokens/s while they were read, with gaps of up to 1.7 s; each long prompt took about 69 s ([evidence](../../../evidence/2026-11-30-rsc21-tier-restore/), run B).
- **Small turns.** Turns that add fewer than about 2K tokens recompute 2K-5K, because the draft model's window is refilled. The `checkpoint-draft-window` setting reduced that in a test; it is not set in the shipped config ([evidence](../../../evidence/2026-11-29-rsc21-draft-window/)).
- **Host-memory KV tier.** The shipped build turns it off on this mixed-card config. The patch that keeps it on is experimental: one run with the tier on beside a decoding request hung the GPUs and the cause is open. Do not rely on it.

