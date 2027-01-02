# Serving manifest: how one is made, how the engine starts from it

Operator guide for the Radiance serving manifest, edition 3 (`bigcherry/v3`). The contract itself is
[the spec](../../../design/serving-manifest-v2/spec.md) and its [schema](../../../design/serving-manifest-v2/serving-manifest.v3.schema.json);
every field and its type is in the generated [field table](../../../design/serving-manifest-v2/serving-fields.md). The configuration an
operator authors is one native Radiance YAML per serving config ([configs README](../../../../layouts/radiance/README.md), design:
[radiance-native-config-x-bigcherry.md](../../../design/radiance-native-config-x-bigcherry.md)); the manifest is what the owner writes from it.
This page is how to use them.

**One configuration method.** Author the native YAML; the serving owner records the admitted start in a manifest.
The manifest describes what to serve, how to place it and the memory plan. It embeds the exact bytes of the native YAML it was made from (`spec.native_config`:
the file, its SHA-256 and the resolution root), so a change to either half changes the plan key and the stored-manifest identity.
Direct engine flags (`--tp`, `--kernels`, `--no-prefix-cache`, ...) are retired in favour of it. There is no v2 reader, no TOML
catalogue of layouts and no `--set` on a managed start.

## Who does what

| Tool | Role |
|---|---|
| `bc-serve serve/start/stop/status` | Native production owner: reads the config's YAML, seals it, measures and validates the plan, owns the engine and its lifecycle; also `explain` and `quality`. |
| `radiance --config FILE --bc-admission-fd FD` | The stock YAML entry plus the owner's sealed admission (rad0070); the engine reads no manifest. |
| `libbc_expert_runners.so` | Runs the helpers on threads of the engine. Their typed settings (each role's projection of `M`) travel in the sealed admission, in helper order. |
| `r3_moe_worker --settings-fd FD --role helperN` | Lab program: one helper alone, for replays and kernel timing (`bc-serve helper-exec`). No serving start uses it. |

## How a manifest is made

The owner makes it; an operator does not write one by hand.

```bash
bc-serve start CONFIG --model-root DIR --run-dir DIR [--configs DIR] [--engine-binary PATH]
bc-serve start CONFIG --native-config NAME.yaml --model-root DIR --run-dir DIR     # select a private layout file
bc-serve explain CONFIG --native-config NAME.yaml --model-root DIR                 # the same admission, offline: inspect without starting a server
```

- `CONFIG` selects `CONFIG.yaml` under `--configs DIR` or `BIGCHERRY_CONFIGS`. A release carries no layouts.
  `--native-config` selects a single private file instead. Edit the YAML to change serving settings.
  The owner detects machine facts and reads power policy and calibration separately.
- The owner seals the YAML, asks the matched engine to inspect it (`radiance --bc-inspect-native-config`), reconciles the result with the
  `x-bigcherry` section and writes the manifest. The manifest is written in-process by the owner (there is no `--write-manifest` command). A manifest is immutable: an existing file is refused, and the result is read
  back through the owner's strict reader.
- A serving manifest carries a **measured plan**. A named `serve` or `start` reuses the stored startup measurement for its reuse key from the
  work root's store (`--work-root`; the key is the model, the ordered cards with their VRAM and the memory-shaping engine settings; the full
  list is in the serving component's README). With nothing else changed the stored manifest is replayed; with another build, name, power
  profile, file or unkeyed setting the measurement (plan, rank demand, resident host memory) is sealed again without a measuring engine and
  recorded as `plan_carried_from`. With no stored measurement it measures first: the helpers come up on their cards, the engine runs to the end
  of its memory plan (`--plan-memory FILE --plan-memory-ranks FILE` on an unmeasured manifest) and exits, and the owner writes the measured
  manifest from that plan and stores it. A stored measurement that bc-serve or the engine's plan check refuses is measured again in the
  same start (once). There is no command that replays an arbitrary manifest file. Run a measuring start under the `gpu` lease. An unmeasured manifest is accepted only by a measuring start.
- A serving start is production-only: it takes no lab experiment, live-policy override or calibration option. Only `bc-serve quality` takes a forced placement schedule (below).
- A lab arm that changes a setting authors its own YAML (`tools/lab/radiance/arm_yaml.py` writes a copy of a config with targeted changes);
  see [Campaign arms](#campaign-arms).

Inspect without starting: `bc-serve explain CONFIG [--json] ...` shows the effective intent of a config (see the [runbook](RUNBOOK.md)).

## Configs and engine-only manifests

A serving config names which cards run the engine and which hold experts, for one model, in `x-bigcherry.ranks` and `x-bigcherry.helpers`.
It is read at run time from `--configs DIR` or `BIGCHERRY_CONFIGS` (a release carries no layout), so a model, split or topology is defined without a rebuild. Only the
card types (`engines/radiance/archs.yaml`) are compiled in. The owner selects the cards by architecture from the host's detected GPUs; a
config never names device addresses. An engine may be a list of `{arch, count}` groups in rank order, a world of more than one card type.
A configuration with no host KV tier (`memory.host-kv-mib: 0`, the engine-only default) has a retention target of 0 tokens, and a dense
model is a valid engine-only model for the measured manifest.

`memory.host_kv_mib` (YAML `x-bigcherry.memory.host-kv-mib`) accepts:

| Value | Target |
|---|---|
| Integer MiB, including `0` | Fixed amount; `0` disables the tier |
| `auto` | The named contract default `host_kv_auto`: `1.5x kv` |
| `'<n>x kv'` | Decimal `n > 0` times the measured VRAM paged KV cache, represented by the host tier's aggregate block geometry across all ranks |
| `'<n>x session'` | Decimal `n > 0` times one maximum-length session's paged KV, rounded to blocks |

For example, `memory: {host-kv-mib: '2x session', host-system-reserve: 0.2}`.
Expressions are parsed at config load; malformed, zero, negative and nonfinite multipliers are
refused by name (`memory.host_kv_mib`). There is no pool-plus-one minimum or concurrency cap.
Finished conversations can add retained history beyond concurrent sessions.

Expression byte targets round upward to sufficient whole MiB before caps; fixed MiB targets remain ceilings.
Every target, including a fixed amount, is capped by host room after other consumers and
checkpoint storage, while leaving a system reserve free. `memory.host_system_reserve`
(YAML `host-system-reserve`) accepts integer MiB or a fraction of MemTotal strictly between
zero and one. Its proposed contract default is **0.2 (20%)**, pending owner confirmation:
about 38 GiB on a 188 GiB system. The effective reserve is the larger of this request and
the calibrated reserve. Effective room uses MemAvailable
and respects effective memory cgroups and live driver pin headroom.
This is not a measured pin-registration capacity guarantee.

For recurrent/window state, the useful capacity cap is one full context per planned checkpoint
slot: a reusable history needs a surviving snapshot. Pure paged KV has no finite history cap.
Both respect the manifest's exact integer byte budget (2^53 - 1 bytes). The tier is off if no
paged KV group exists or the target/room cannot fit one block; retention `discard` also keeps
it off. The explanation names the expression, room, reserve and any checkpoint/wire bound.
Retention targets follow measured host-tier bytes per token independently of concurrency.

| Config shape | Manifest |
|---|---|
| engine card + helper groups (the flashnext configs) | `processes.helpers` per helper, `handoff`, `helper_common`, a planned owner map |
| engine cards only (`qwen27b-2xtx`: two RDNA3 ranks, `tp-wire: wht6`) | `processes.helpers` and the owner map empty; **no** `handoff` and **no** `helper_common` |

For an engine-only config, `tp` counts the engine cards. The engine measures its own host memory and needs no handoff.

For two or more engine ranks, keep the existing YAML kernel list. During inspection and managed startup,
`bc-serve` prepends `libexchange_gfx11,libexchange` if neither is named. The manifest records the effective list.
If you name either provider explicitly, the entire list stays as written. Each participating engine architecture
then needs its provider before its ordinary plugins. A single engine rank needs neither provider, even with helpers.
Include the engine plugins and `libref`. With helpers, also include each engine architecture's `mailbox` library
from `archs.yaml`. Helper cards do not count toward `tp`.

A manifest with a
`handoff` or `helper_common` and no helpers, or helpers and no `handoff`, is refused by the reader. An engine-only manifest never reads the
model's expert tables, so a dense model (a container without routed experts, such as the 27B) gets one like any other; only a config with
helpers needs the experts, to plan which ones each helper owns.

## How the engine is started

```bash
radiance --config /proc/self/fd/N --bc-admission-fd M          # serving: the owner's sealed YAML and sealed admission
radiance --config /proc/self/fd/N --bc-admission-fd M --plan-memory PLAN.json --plan-memory-ranks RANKS.json   # measuring start
bc-serve helper-exec M helper0 -- r3_moe_worker   # one helper alone (lab scripts): the recorded manifest's typed settings
```

The engine is the stock `radiance --config FILE` with one extra input, `--bc-admission-fd`: a sealed memfd (all four seals) holding what the
owner derived (ordered rank BDFs, host pool/KV/reserve/checkpoint sizes, the expected memory plan and KV floor, the typed engine/remote
settings, and for a KL run its files); see `components/serving/v2/engine_admission.h`. No manifest file is read by the engine. The engine's own
options come from the YAML, parsed by Radiance's parser; a derived value fills an absent or auto option, agrees with an authored one, or the start is
refused naming both. A serving start checks the live memory plan against the plan in the admission before any weights load; there is no switch to
skip it. With a host pool of 0 on several ranks the plan's one expert budget may be below the floor; the engine then checks every rank's final
pool instead, and refuses with `BC_CFG_PLAN_MISMATCH` before reading a weight. The rank receipt of a measuring start carries, per card,
`engine_expert_bytes` (that rank's experts) and `engine_expert_resident_bytes` (all of them, or 0); an older receipt has neither.
`cache_tokens` (one for the start) is what the final split caches. The automatic RAM cache and the room for snapshots are sized by
it; without it, by the plan's common split. An unstated or `auto` RAM cache is 1.5 times that card cache.

The engine also applies the manifest's hand-off settings to its environment at start, before it initialises, so the manifest is the only place they are configured and they win over a value inherited from the calling environment: `R3_MOE_WORKER` (set when the manifest has helpers), `R3_MOE_WORKER_SHM` (`spec.handoff.transport.shm`), `R3_MOE_WORKER_MAX_ROWS` (`transport.max_rows`), `R3_MOE_WORKER_SKIP_OWNED` (`transport.skip_owned`), `R3_MOE_WORKER_HISTOGRAM` and `R3_MOE_WORKER_HISTOGRAM_PERIOD_S` (`telemetry.histogram_file`, `telemetry.period_s`). Kernel switches that were environment variables are manifest fields under `spec.processes.engine.kernels` (contract amendment 14): `attn_native` (`R3_ATTN_NATIVE`), `moe_native`, `moe_fp16`, `moe_ahalf` (`R3_MOE_*` in the engine process), `gfx12_moe_gemv` (`BC_GFX12_MOE_GEMV`), `all_reduce_wire4` (`R3_AR_WIRE4`) and `fuse_stage` (`R3_MOE_WORKER_FUSESTAGE`, amendment 16). `R3_MOE_WORKER_COMBINE` is set from `helper_common.combine.enabled` so the engine agrees with the helpers. Each is an `x-bigcherry.kernels` entry (`attn-native: true`), and rad0070 sets the variable from the field before the engine initialises (generated from the registry's `env_setting`), so a value in the inherited environment loses to the manifest and an absent field leaves the kernel's own default. The lab-only patch and diagnostic-build switches are optional members of `spec.experiment.engine` (amendment 17): `routing_evidence` (`RAD_ROUTING_EVIDENCE`), `shadow` (`R3_MOE_WORKER_SHADOW`) and `mask_only` (`R3_MOE_WORKER_MASK_ONLY`), applied the same way and refused by the `production` profile.

## Where a setting lives

Every setting is authored once, in the config's YAML: Radiance's own options in its sections (`models.<id>.<key>`, `server.<key>`), and what
Radiance has no option for in the closed `x-bigcherry` section (`service`, `memory`, `handoff`, `helper`, `kernels`, `ranks`, `helpers`). The
[design](../../../design/radiance-native-config-x-bigcherry.md) maps every former resolver key to its place; the
[configs README](../../../../layouts/radiance/README.md) shows the file. A managed start refuses `--set`. A key derived from the
config or the host (`tp` from the rank count, `kernels` from the architectures, the runtime home, the host pool when the plan decides it) is
not authored.

The engine-side experiment fields of `spec.experiment` (lab profile only, written by the strict writer, never by a serving start):

| `spec.experiment.engine` field | Engine flag |
|---|---|
| `profile_ops` | `--profile-ops` |
| `kv_resident` | `--kv-resident` |
| `debug_selection` | `--debug-selection` |
| `deterministic` | `--deterministic` |

## Errors

A manifest that fails the strict reader is refused with a stable error code and the offending field
(`engines/radiance/components/serving` `errors.md`; the spec's error section). Native start reports typed serving refusals for canary, plan/admission and session ownership failures; the historical shell exit codes are not a supported interface.

## Campaign arms

A campaign arm that serves from a configuration names it under `serving`. The harness does not write a manifest for an arm: the owner does.

```json
"serving": {"config": "qwen27b-2xtx", "native_config": "tools/lab/radiance/27b-native-kld/attn-native.yaml"}
```

`config` is the serving config the arm's file is a copy of (it decides the model and the engine cards on this host) and `native_config` is the
arm's own YAML, written with `tools/lab/radiance/arm_yaml.py` (a repository-relative path is resolved from the checkout). A native arm takes no
`set`, no `server_args` and no `heat`; a changed value is a change in the file. It needs `execution_evidence: "observe"` and, today, a
`quality_only` job: the radiance adapter scores it with `bc-serve quality CONFIG --native-config YAML --model-root DIR --kld-ref DIR --kld-out FILE`,
which plans, seals and runs the finite KL score under the owner (helpers included). `bc-serve quality` only scores, so the job names a
stored reference (`quality.reference_dir` and `quality.reference_metadata`) rather than recording one; `quality.args` must be empty. See
`tools/lab/radiance/27b-native-kld.json`. Throughput arms that serve from a native YAML are not wired into the campaign harness yet.

### Forced placement in a lab run

`bc-serve quality ... --lab-experiment FILE` scores with a forced placement schedule, and foreground `bc-serve serve ... --lab-experiment FILE`
serves with one (`start` and replay have no such option). FILE is the
JSON object the writer puts in `spec.experiment`, holding only `placement` with `mode: "forced_churn"` and a `forced` schedule; it is read and
checked whole before any plan (the manifest's own rules: a swap names both experts, a move names a destination helper, a step list of 1 to 1024,
`repeat` 1 to 1000000). The run measures afresh on the production plan, then writes a lab-profile manifest carrying the schedule (kept as
`lab-experiment.json` in the run dir); the named-config store is not read or written. Helper 0 issues one proposal per step once the engine
has completed its first lane request, so the swaps land during the scoring pass, not before it; `pace_requests` spreads them over completed
lane requests. When the score is over the owner asks helper 0 for its report and fails the score unless every transaction committed with none
aborted or in flight; the `forced_placement` event of the session record carries the counts and each resolved swap (layer, expert, destination
helper).

A lab serve is the same run held open for the operator's own workload. It prints a `LAB RUN` line at start and records a `lab_run` event. It
takes no `--allow-power-apply`, and a plan that would apply a power profile is refused before the power admission, so the config must select
stock power. The check runs when the stop is asked, while the helpers are still running: the counts are printed and recorded, and the exit is
nonzero unless every step of the schedule committed with none aborted or in flight, so drive enough load for the schedule to finish before
stopping. A lab serve stopped before it is serving also exits nonzero. A run that must cover a given number of transactions sets it in the
schedule (`steps` times `repeat`) and reads `expected` in the report.

Every quality run (with or without the file) writes `owner-map.json` to the run dir before scoring: per helper its index, role, GPU, arch, tier,
formats, expert count and bytes, and `experts` as `[layer, expert]` pairs (the initial owner map; the layout is deterministic, so the control arm's
file serves for the arms that follow). A swap is legal when its two experts are on different helpers and each helper holds the other expert's
format: a tail helper (gfx1030) holds `w4nl64` only, so pick pairs whose experts are `w4nl64` on both sides; helper indexes in `move` and
`auto_swap` are the `index` of that file.

An explicit swap list (two transactions, repeated twice):

```json
{"placement": {"mode": "forced_churn", "forced": {"repeat": 2, "steps": [
  {"kind": "swap", "a_layer": 0, "a_expert": 3, "b_layer": 0, "b_expert": 9},
  {"kind": "swap", "a_layer": 0, "a_expert": 4, "b_layer": 0, "b_expert": 12}]}}}
```

`auto_swap` exchanges the lowest-numbered eligible (layer, expert) pair owned by helper `a_layer` and helper `a_expert` (here the two helper
indexes x and y, not a layer and expert), excluding the experts moved by the previous transaction:

```json
{"placement": {"mode": "forced_churn", "forced": {"repeat": 8, "pace_requests": 16, "steps": [
  {"kind": "auto_swap", "a_layer": 0, "a_expert": 2}]}}}
```

`move` (`a_layer`, `a_expert`, `destination`) sends one expert to another helper.

`R3_MOE_WORKER_*` arm settings, `R3_MOE_WORKER_LAYOUT` and `BC_SERVING_MANIFEST` are gone. Jobs that used them and could not be migrated
are archived in `experiments/radiance/archive-helper-env-jobs/` and `experiments/radiance/archive-engine-only-jobs/`.

## Retired helper kernel settings

The helper uses the W4 defaults. The engine keeps its three public MoE switches.
Run `bc-serve records-migrate --root <work-root>/cache/named-configs --apply` once to
preserve measurements from plans with retired helper switches or the GEMV probe.
Otherwise the next start of an affected layout reports the unusable plan and measures again.

## Migration status

| Step | State |
|---|---|
| Engine and helpers read a manifest; the engine admits the plan it carries | done (RSC06, RSC08) |
| One native YAML per config with a closed `x-bigcherry` section; the TOML catalogue, layout files and v2 readers removed; the manifest embeds the sealed YAML (edition 3) | done (RUM04) |
| Native owner: `serve`/`start`/`stop`/`status`/`explain`/`quality` from a sealed config, stored-manifest replay, session tests on the v3 fixture | done (RUM04) |
| Lab arms author their own YAML (`arm_yaml.py`); `27b-native-kld.json` runs through `bc-serve quality` | done in code; not yet run on hardware |
| Throughput campaign arms serving from a native YAML | pending |
| The engine reads its environment settings from the manifest | partly: kernel and hand-off switches are typed settings; the remaining `RAD_*`/`BC_GFX12_*` bridges stay until their consumers move |
