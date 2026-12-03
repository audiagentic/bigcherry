# Radiance serving configs

A serving config is **one native Radiance YAML file**, `engines/radiance/configs/NAME.yaml`; the file name is the config name
(`bc-serve start NAME`). There is no other catalogue: the RSC12 TOML files and the layout files are gone. Plan: RUM04, design:
[radiance-native-config-x-bigcherry.md](../../../docs/design/radiance-native-config-x-bigcherry.md).

The example is a dense 27B layout with engine ranks only. For a layout with
MoE helpers, see [Flash-Next on four GPUs](flashnext-4gpu.yaml).

```yaml
cards: [0, 1, 2]                    # Radiance: rank visibility order (a managed start requires [0..tp-1])
server:
  host: 127.0.0.1
  port: 36080
  kernels: libr3,libr4d,libref
models:
  qwen27b:                          # exactly one model
    model: radiance/StillDeadcode/qwen3.8-27b-iq8r-dflash/qwen3.8-27b-iq8r-dflash.rad
    tp: 3
    tp-wire: exact
    max-model-len: 262144           # context and sessions are authored here, once
    max-num-seqs: 8
    kv-cache-dtype: bf16_i8
    tp-ownership: "kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12"
x-bigcherry:                        # what BigCherry owns and Radiance has no option for
  schema: 1
  description: "..."
  variant-of: qwen27b-tp3-q8      # optional: provenance of a variant, with differs
  differs: [models.qwen27b.max-model-len]
  ranks: [{arch: "gfx1100", count: 2}, {arch: "gfx1201", count: 1}]
  memory: {host-pool-mib: 0, host-kv-mib: auto}
```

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
  matched engine) offline: it uses the matched engine's config inspector without starting a server or helpers. The released bundle ships every `NAME.yaml`
  (`tools/bigcherry/release/runtime_assets.py NATIVE_RELEASE_PROFILES`).

### Automatic host KV tier

With `x-bigcherry.memory.host-kv-mib: auto`, the tier uses the host room left after consumers,
checkpoint storage and reserve, including the free pin-memory limit. There is no concurrent
working-set cap or VRAM pool minimum: the overlap method can reclaim host copies still in VRAM,
and finished conversations add retained history beyond concurrent sessions. For recurrent/window state,
the useful capacity cap is one full context per planned checkpoint slot: a reusable history needs
a surviving snapshot. Blocks round up per context. Pure paged KV has no finite history cap. Both
respect the manifest's exact integer byte budget (2^53 - 1 bytes). Auto is off if no
paged KV group exists or the room cannot fit one block; retention `discard` also keeps the tier off.
The explanation names the host-room, checkpoint-history or representable-capacity bound. Retention targets follow the
host tier's measured bytes per token independently of concurrency.

### Power profile

Shipped model configurations name no power profile, so they use `default` from `<work-root>/power-profiles.yaml`.
`x-bigcherry.power: {profile: NAME}` in a config selects another profile of that file.

- **The file.** A serving start creates it when missing: `stock` (no settings, writes nothing) and `default`, which
  extends `stock`. A file without `default` gets that line added; if that cannot be done without changing anything else,
  the start warns, prints the lines and writes nothing to the cards. Without `--work-root` there is no file and the same
  two profiles apply. `explain` only reads. A release upgrade does not touch the file.
- **Profiles.** `extends` names a parent; a rule overrides the parent's rule for the same (role, arch) setting by
  setting, `null` removes an inherited setting and a new rule is added. A loop or an unknown name refuses the start before
  any write. Every profile in the file is checked, selected or not. The start log shows the chain and effective settings.
- **Efficient.** `engines/radiance/examples/power-profiles.efficient.yaml` is an example that nothing loads: copy its
  `efficient` profile into the file and set `default: {extends: efficient}`; `default: {extends: stock}` goes back.
- **Applying.** A profile with `default_mode: apply` is applied at start and restored at stop; others apply only with
  `--allow-power-apply`. A setting outside the card's probed range, or a gfx1100 VDDGFX offset without an SCLK maximum,
  refuses the start before any write. Every write is read back and journalled, and the originals are restored at stop
  (`bc-serve power-recover` restores an unresolved journal). This shows the writes work and are undone, not that the
  settings are stable under load.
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
