# Radiance serving configs

| Path | What |
|---|---|
| `production/` | one layout for each model, the ones the owner ordered |
| `test/` | every other layout ([notes](test/README.md)) |
| `index.toml` | who holds each production place, and why each test layout exists |
| `heat/` | the expert heat files layouts name as `@layouts/heat/NAME` |
| `graphs.json` | the kernels each recorded layout selects |

`bc-serve` reads the folders it is given: set `BIGCHERRY_CONFIGS` to `production` and `test`, or pass `--configs`.

A serving config is **one native Radiance YAML file**, `production/NAME.yaml` or `test/NAME.yaml`; the file name is the config name
(`bc-serve start NAME`). There is no other catalogue: the RSC12 TOML files and the layout files are gone. Plan: RUM04, design:
[radiance-native-config-x-bigcherry.md](../../docs/design/radiance-native-config-x-bigcherry.md).

**Upgrading from TOML overlays.** Remove `--site`, `--profile` and `--set` from launch commands.
Copy the layout to a private directory and edit that YAML, keeping any relative heat files available.
Review memory limits before starting. Site-only hard caps and floors no longer apply automatically.
Use `x-bigcherry.memory` to specify the host pool, KV target and system reserve, and `budget-mib`
on a helper group for its budget. Inspect the result with
`bc-serve explain NAME --configs DIR --model-root ROOT --json`.

Start with [the offline feature report](../../docs/guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
for a new container or to compare two candidate files.
See [Deploying a Radiance model](../../docs/guides/RADIANCE_EXTENSIONS.md) for kernel selection,
ownership, cache, helpers and the Nano deployment. Check the selected rows on each rank.

The example is a dense 27B layout with engine ranks only. For a layout with
MoE helpers, see [Flash-Next on four GPUs](production/flashnext-4gpu.yaml).

```yaml
cards: [0, 1, 2]                    # Radiance: rank visibility order (a managed start requires [0..tp-1])
server:
  host: 127.0.0.1
  port: 36080
models:
  qwen27b:                          # exactly one model
    model: radiance/StillDeadcode/qwen3.8-27b-iq8r-dflash/qwen3.8-27b-iq8r-dflash.rad
    tp: 3
    tp-wire: exact
    max-num-seqs: 8                 # max-model-len is left out: the model's own maximum, or what the cache holds
    kv-cache-dtype: bf16_i8
    tp-ownership: "kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12"
x-bigcherry:                        # what BigCherry owns and Radiance has no option for
  schema: 1
  min-release: "2130.7.0"           # bc-serve composes server.kernels from archs.yaml
  description: "..."
  variant-of: qwen27b-tp3-long-q8      # optional: provenance of a variant, with differs
  differs: [models.qwen27b.rope-scaling]
  ranks: [{arch: "gfx1100", count: 2}, {arch: "gfx1201", count: 1}]
  memory: {host-pool-mib: 0, host-kv-mib: auto}
```

Every key, its allowed values and what happens without it: [SETTINGS.md](../../docs/reference/engines/radiance/SETTINGS.md).

- **Two halves, one file.** Everything Radiance has an option for is in its own sections, parsed only by Radiance's parser (the
  engine's `--bc-inspect-native-config` returns what it read). `x-bigcherry` is skipped by Radiance and is a closed, typed schema
  (`schema: 1`: service, memory, handoff, helper, kernels, ranks, helpers) that bc-serve decodes from the same sealed bytes.
  A value is authored once: never both in the native section and in `x-bigcherry`.
- **Machine facts are not authored:** the runtime home (derived from the bundle or from `--engine-binary`), device addresses,
  host pool and KV tier (the memory plan unless `x-bigcherry.memory` overrides one). `server.port` is the one in the file.
- **No `--set` on a managed start.** A lab arm authors its own YAML (`tools/lab/radiance/arm_yaml.py` writes a copy with targeted
  text edits at named YAML paths) and passes it with `--native-config`.
- **Variants** are whole files that say what they change (`variant-of`, `differs`); a test over every pair fails when the files
  differ anywhere else.
- **Evidence** stays in comments above the key it justifies. Quote strings that YAML 1.1 reads as booleans (`"off"`, `"on"`).
- `bc-serve explain NAME --native-config NAME.yaml [--json]` runs the same admission as a start (inspect and reconcile with the
  matched engine) offline: it uses the matched engine's config inspector without starting a server or helpers.
- A release carries no layout and no heat file: an installed `bc-serve` reads them from these folders on the host.
- `x-bigcherry.min-release: MAJOR.MINOR.PATCH` (optional) names the oldest release the layout works with; an older one
  refuses it. State it only when an older release fails. A development build notes that it cannot compare.
- `x-bigcherry.calibration` holds values measured on this arrangement, in `calibration.yaml`'s entry form without
  `match.layout`. They rank above the release's values and below what the host has refitted.

### Context length and KV cache size

From `rad0130_context_defaults`, in every release after bc-radiance 2120.5.0.

| Key under `models.<id>` | Omitted | Stated |
| --- | --- | --- |
| `max-model-len` | The model's trained length, or what a YaRN rotary reaches (`rope-scaling: yarn:F[:ORIG]`, or the container's own), lowered to what one sequence finds in the KV pool | Served as stated |
| `kv-cache-tokens` | The largest cache that fits | The cache's size in tokens over all sequences |

- A derived length is a ceiling. The KV floor and ceiling are sized by the trained length at most, so what YaRN adds comes
  only from VRAM nothing else wants. State `max-model-len` or `kv-cache-tokens` to take that room from resident experts.
- `kv-cache-tokens` that does not fit is lowered to what fits, in whole blocks, and `max-model-len` above the cache is
  lowered to it: one session then gets the whole cache. Each is a warning with both numbers, and
  `--strict-production-features` stops on it. Only a cache that cannot hold one block is refused. A length the card cannot hold next to
  the experts' floor is lowered too: more experts go to host RAM, and a start is refused only where the RAM has no room
  for that larger host pool.
- Shipped configs leave `max-model-len` out and allow 8 sessions. The number of sessions never limits one session:
  sessions share the cache. Where experts and cache share a card, `kv-cache-tokens` holds the cache at one session of the
  model's maximum and the experts get the rest. Dense layouts (the 27B and Glimmer) state none, nor does `nemochonk-tp3-xtx` (its experts stay resident beside the larger cache) or `flashnext-4gpu-bf16i8`,
  where a full-length cache does not fit: there the cache's size is the session limit.
- With no `kv-cache-tokens`, `kv-cache-priority` says who gets the card on a routed model. `experts-first` (the
  default) keeps every expert on its card and the cache takes the rest, also when the ranks hold different counts
  (`expert-split`); when they do not all fit, the cache keeps one session. `kv-first` gives the cache what the experts'
  floor leaves. A stated size wins over both.
- `gpu-headroom-mib` is the VRAM to leave free, not a way to size the cache.
- The engine logs `context limit: N tokens (model|YaRN|cache|explicit)` and `/v1/models` reports that number. The measured
  plan carries it, so a repeated start reuses the plan. Static YaRN changes every prompt, so it stays opt-in.
- Image, audio and other generator plugins keep their own defaults.

### Automatic host KV tier

`memory.host_kv_mib` (YAML `x-bigcherry.memory.host-kv-mib`) accepts:

| Value | Target |
|---|---|
| Integer MiB, including `0` | Fixed amount; `0` disables the tier |
| `auto` | The named contract default `host_kv_auto`: `1.5x kv` |
| `'<n>x kv'` | Decimal `n > 0` times the measured VRAM paged KV cache, represented by the host tier's aggregate block geometry across all ranks |
| `'<n>x session'` | Decimal `n > 0` times one maximum-length session's paged KV, rounded to blocks |

For example, `memory: {host-kv-mib: '2x session', host-system-reserve: 0.2}`.

A layout that states nothing gets the larger of 12,288 MiB and `auto` (compared before free memory and checkpoints
limit either), and the start log says which.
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

### Time limits

`bc-serve` bounds each phase of a session. A config overrides a limit with `x-bigcherry.limits: {KEY: SECONDS}`; an
absent key keeps the default. `explain` and the start log print each value and where it came from. Unknown keys and
values below 1 are refused.

| Key | Default | Bounds |
|---|---|---|
| `helper-ready-s` | 180 | one serving helper's ready line |
| `health-s` | 600 | engine start to `/health` |
| `canary-s` | 90 | the start canary |
| `stop-grace-s` | 60 | each stop stage of the engine, and the card release |
| `helper-stop-s` | `stop-grace-s` | each stop stage of a helper |
| `quality-s` | 1800 | a KL score or record run |
| `measuring-helper-s` | 900 | one measuring helper's ready line |
| `measuring-engine-s` | 900 | one measuring engine run |
| `detached-start-s` | sum of the phases | how long `start` waits |
| `stop-wait-s` | sum of the stop stages | how long `stop` waits |

`start` waits for the health limit while the config is inspected, then for the sum of the phases the session has entered:
a measuring pass is one `measuring-helper-s` per helper plus `measuring-engine-s`, the serving start one `helper-ready-s`
per helper plus `health-s` and `canary-s`. A second measuring pass adds its own. A stated `detached-start-s` or
`stop-wait-s` below what its phases allow is not used: the sum is, with a warning.

### Power profile

Shipped model configurations name no power profile, so they use `default` from `<work-root>/power-profiles.yaml`; a config
that needs stock power names `stock`, with the reason in its comment.
`x-bigcherry.power: {profile: NAME}` in a config selects another profile of that file.

- **The file.** A serving start creates it when missing: `stock` (no settings, writes nothing) and `default`, which
  extends `stock`. A file without `default` gets that line added; if that cannot be done without changing anything else,
  the start warns, prints the lines and writes nothing to the cards. Without `--work-root` there is no file and the same
  two profiles apply. `explain` only reads. A release upgrade does not touch the file.
- **Profiles.** `extends` names a parent; a rule overrides the parent's rule for the same (role, arch) setting by
  setting, `null` removes an inherited setting and a new rule is added. A loop or an unknown name refuses the start before
  any write. Every profile in the file is checked, selected or not. The start log shows the chain and effective settings.
- **RX 6900 XT.** It reports a voltage offset of zero and no range for it: give it clock and cap settings only. Bundle
  2130.9.0 and earlier refuse to start such a rule on this card.
- **Efficient.** `engines/radiance/examples/power-profiles.efficient.yaml` is an example that nothing loads: copy its
  `efficient` profile into the file and set `default: {extends: efficient}`; `default: {extends: stock}` goes back.
- **Applying.** A profile with `default_mode: apply` is applied at start and restored at stop; others apply only with
  `--allow-power-apply`. A setting outside the card's probed range, or a gfx1100 VDDGFX offset without an SCLK maximum,
  refuses the start before any write. Every write is read back and journalled, and the originals are restored at stop
  (`bc-serve power-recover` restores an unresolved journal). This shows the writes work and are undone, not that the
  settings are stable under load.
- **A killed owner.** From bundle 2140.7.1, a start that applies power restores one leftover journal itself when it
  holds the power owner lock and no other process has the cards open. It leaves busy cards alone. With more than one
  unresolved journal it writes nothing and refuses the start: a person decides which journal holds the original
  settings, moves the others out of `<work-root>/power/journals` (keep them) and runs `bc-serve power-recover` for that
  one, which refuses while another is unresolved.
- **Writes** need `--work-root` (equal to `BC_WORK_ROOT` where the host sets it) and its power owner lock. Deciding who
  may use the cards is the host platform's business. Stock baseline and parity arms select `stock` explicitly, so keep that
  profile in the file.

### Managed tuning enhancements (RSC19)

The native YAML remains authoritative for native engine options. BigCherry's
owned serving component projects values from the matched Radiance parser;
it does not parse native options again or implement a second scheduler.
Explicit native values override upstream defaults through the native parser.
New upstream native options should be inspected and qualified, not duplicated
under x-bigcherry.

The managed child environment does not inherit RADIANCE_ tuning, kernel
selection or diagnostic variables (nor the existing reserved RAD_, R3_, BC_,
BIGCHERRY_ and device-visibility settings). The owner supplies the selected
runtime home and device visibility. Use a non-reserved environment name for
an explicitly referenced API credential; unmanaged direct Radiance invocation
retains its own environment semantics. An approved lab arm authors native YAML
with the existing arm_yaml tool, rather than inserting ambient overrides.

The existing typed manifest fields for attention prefill precision, busy
prefill chunk, recurrent state precision and TP compression threshold now join
the native tuning projection. Reconciliation checks the presence and value of
all projected fields. The projection is not a new authoring schema. It records
authored intent; engine bring-up may still resolve defaults or refuse a
combination. The matched inspector v3 receipt also records parsed scheduler
interleave steps/share, mixed-step target, room gate, long-prefill threshold and
preemption wait, with explicit authorship flags. Omitted interleave, fixed zero,
`auto` (share 0.25), and `auto:1` are distinguishable. This is parse-time evidence,
not a claim of effective bring-up policy. The owner rejects malformed or
inconsistent receipts; effective-value reconciliation remains under RSC19.


### Engine diagnostics

From `bc-radiance-2090.6.4`, set diagnostics in the managed YAML rather than
exporting `RADIANCE_LOG` or `RADIANCE_DUMP_BUF` in the shell. Add this under the
existing `x-bigcherry` mapping:

```yaml
x-bigcherry:
  diagnostics:
    log-level: trace
    probe-buffers: "pre_attn,logits"
```

To compare each device op against the reference on the shapes a run issues, add `op-oracle: "*"` (or op names)
with `op-oracle-from` and `op-oracle-max` to bound the issue window; a step takes minutes.

To time every dispatch of a run on the first card (kernel plugins' launches included, nothing synchronised), add
`aql-stamp: "8"` (one pass in 8) and `aql-stamp-out: /path/to/stamps.csv`; each line is pass, sequence, queue, kernel, start
and end in ns. `tools/lab/radiance/handoff_layer_cost.py` reduces it for the hand-off ops.

Buffer probes print only at `trace` level. Choose comma-separated buffer names
declared by your model's graph; each name can optionally end in `:rows` to
request a row count. After-pass dumps can show reused memory when buffers
share storage at different points in the pass. Don't use a dump alone to
identify the first failing layer.

### Tuning qualification and configuration evidence

VTP59/VTP60 tune native YAML arms using the existing arm_yaml writer, not
environment overrides. For a managed GPU measurement, capture
`capture_tuning_receipt` from `bigcherry.bench.radiance_lab_records` before
and after the workload. It binds native /diagnostics performance rows to the
admitted session, manifest digest, build and model/layout identity. Direct
manifest fields are reconciled automatically; the experiment must supply its
additional expected native diagnostic values (for example mixed-step target).
Missing, duplicate, contradictory or changed receipts are nonpass. The
existing native-lab ingestion accepts paired
`native-tuning-receipt.v1.json` and `native-tuning-receipt-end.v1.json` in
the run directory and retains them as evidence, without upgrading numerical
quality or attestation validity. Do not archive the entire diagnostics document.

This is a lab qualification seam, not a replacement for the serving owner's
admission or the planned matched-build runtime reconciliation. Dynamic defaults
and capability checks remain engine-owned. The matched owner now journals the parsed scheduler under session selection
with the sealed native YAML SHA-256, including on replay. The adapter derives
stable scheduler expectations from that receipt (pass an empty expectations
dict to use it); older owners need explicit arm expectations. Omitted interleave
is left to native bring-up. Qualify per model, topology and workload with
independent quality gates before production YAML changes.
