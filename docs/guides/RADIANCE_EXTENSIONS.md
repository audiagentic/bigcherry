# Deploying a Radiance model on BigCherry

Use the [native profiles](../../engines/radiance/configs/README.md) as working examples. Start in
[configs/candidates](../../engines/radiance/configs/candidates/) so a trial cannot replace a shipped default.
Radiance reads server and model settings. The BigCherry owner reads `x-bigcherry`, resolves cards,
helpers and memory, and launches the selected engine. Passing `explain` checks configuration.
It cannot establish that a plugin accepts the model or that kernels cover every rank.

## Review features before creating a config

From a checkout with Python 3.11+ and PyYAML, use the offline report before
selecting a template with `bc-serve init`. It reads authored YAML and optionally
the metadata section of a RAD format 2 container. It needs no GPU, server,
model weights in memory or installed engine. It writes no config or plan.

```bash
export PYTHONPATH=tools
cfg=engines/radiance/configs
python3 -m bigcherry feature-report
python3 -m bigcherry feature-report --inventory --json
python3 -m bigcherry feature-report --container "$MODEL_ROOT/$PACK"
python3 -m bigcherry feature-report --all --model-root "$MODEL_ROOT" --json
python3 -m bigcherry feature-report --diff \
  "$cfg/candidates/nemochonk-tp3-pair.yaml" "$cfg/candidates/nemochonk-tp3-three.yaml"
```

Set `MODEL_ROOT` to the model directory and `PACK` to the relative container
path. With no inputs the catalogue lists each feature's provider, plan,
controls and smallest trial. Use a YAML path alone to inspect authored intent.
Pass `--model-root` to match the declared pack. Missing packs stay visible.
The two Nano candidates above should differ in ownership while retaining
the same expert split. The diff compares feature decisions and settings,
so also check the model identities before interpreting an A/B.

For an unfamiliar model, first inspect its container without a preset.
An explicit zero expert count rules out routed workers. Missing fields stay
unknown. A positive speculative depth does not identify the draft head.
Check declared draft architecture and MTP metadata separately, especially
when both are present. Start with a candidate file and rerun the report.
Resolve blocked combinations before testing. An explicit off setting may
be intentional. Review rows point to possible trials, including experiments
and proposals that have no production switch. The JSON groups common gaps
by feature, reason and affected profiles, and lists unclassified model keys.

The recipe pin describes this checkout. It cannot identify a running build.
Use matched native `bc-serve explain` for parser defaults, rank placement and
admission. Supply `--snapshot PATH` to view an existing MRC03
`feature-states.v1.json` separately. That file has no profile identity,
and its legacy `mtp` field records speculative depth only. Confirm actual
dispatch with device evidence and measure the [qualification checks](#what-to-reuse)
before recommending a default.

### Find a kernel for an unfamiliar format

When a container needs an operation or format you cannot find, search in this order.
Stop at the first match and check its limits against the model on every rank.

1. Check the shipped BigCherry and upstream rows. Check the device and format limits
   in [archs.yaml](../../engines/radiance/archs.yaml) before concluding a kernel is missing.
2. Check the experimental library's `rows.toml` for that card under
   [components](../../engines/radiance/components/).
3. Search [Removed kernels](../reference/engines/radiance/REMOVED_KERNELS.md)
   by row name, format and head size. Read the removal reason before restoring code.
4. If none matches, plan a new kernel.

Start restored work in the experimental library. Follow the current
[kernel library rules](../reference/engines/radiance/KERNEL_LIBRARIES.md) and measure
again on the target card. Do not bring back imitation headers.

### Trace a feature from implementation to run

Use `--inventory` to see the checkout's registered patches, production recipe
membership, experiments, components and settings. Each provider points back
to one or more feature IDs. An inventory entry may be diagnostic or experimental.
A native implementation and a BC patch can both appear on the same row.
Compare their actual semantics before keeping a patch during a bump.

For a measured run use the [existing paired tuning receipts](../../engines/radiance/configs/README.md#tuning-qualification-and-configuration-evidence).
Radiance builds the configuration rows for its startup report and
`/diagnostics` from its own option table. The existing measurement capture
retains selected performance rows and their sources. Use this command on
the original run directory with its session, build and manifest available.

```sh
PYTHONPATH=tools python -m bigcherry feature-report --run-dir "$RUN" --json
```

The report checks both receipts using the same validation as measurement
ingestion. Missing, mismatched or changing observations fail. Rows absent
from both receipts remain unobserved, including newer controls on older runs.
The run identity is separate from any YAML supplied for comparison. Never
archive a raw diagnostics response or infer active kernels from option values.
Add new safe configuration fields to the existing tuning allowlist and
map them in the catalogue. Use [recorder providers](../../engines/radiance/components/recorder/README.md)
only for measurements that native diagnostics and receipts do not supply.

Maintain [the shared catalogue](../../tools/bigcherry/analysis/radiance_catalog.py)
by capability. Keep provider alternatives on one row, add a positive and
negative fixture in [the offline tests](../../tools/tests/radiance/test_feature_report.py),
and rerun the roster check on config or engine changes. Keep tuning values
and runtime defaults in their existing owners.

## What to reuse

| Existing implementation | Controls | What to verify on a new model |
|---|---|---|
| [Glimmer](../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml) | `cards` in TP order, `ranks` by architecture, `tp-wire: exact`, `p2p: "off"`, `tp-ownership` | Match physical devices. `kvfirst` sets the first local KV head, so overlapping slices can copy KV. Verify each query maps to a resident head. Zero owners require explicit plugin support. |
| [Qwen long](../../engines/radiance/configs/qwen27b-tp3-long-q8.yaml) | Independent `lk`, `lv`, `ffn` counts, `kv-cache-dtype: bf16_i8`, host KV, checkpoint and draft scheduling | Check recurrent state and KV separately. Measure cold fill, prefix reuse, resume after eviction and concurrent decode during prefill. Verify the cache reader, writer and attention kernel agree on dtype. Keep RoPE settings model specific. |
| [Flash-Next TP2](../../engines/radiance/configs/flashnext-tp2xtx-r9700.yaml) | `placement: expert_tiered`, `helpers`, `handoff.heat`, `prefix-resume` | Only engine ranks count towards TP. Supply a heat file for the exact model and measure routed bytes, hit rate and stalls. A populated helper stanza alone cannot add a missing architecture path. |
| [Flash-Next four cards](../../engines/radiance/configs/flashnext-4gpu-bf16i8.yaml) | Helper head/tail placement and combine | Verify the helper supports the expert format, input width, activation and reduction. Compare helper off against the same engine ranks and workload. |
| [BigCherry gfx1100 plugin](../../engines/radiance/components/libr3d-bc/) | `server.kernels`, per-architecture library, registration, shape and scratch callbacks | Inspect selected rows for decode, verify and prefill. Compare each new shape to libref. A successful link can still leave a reference fallback on the critical path. |

For a new architecture, inspect its declaration, tensor slicing, cache groups, graph and dispatch
before copying a flag. Keep optional patches in a named [recipe experiment](../../engines/radiance/recipes.toml).
Exercise rejection cases and a second patch application. For new GPU rows check target ISA, launch
constraints, scratch, and numerical parity before enabling graph capture or concurrent execution.
Record the source pin, patch list, model hash, owner explanation, device order, row selections,
memory by rank and raw measurements. Recheck tuning pins after any of those inputs changes.

## Nano 95B-A7B deployment trial

For normal use start with the [selected Nano configuration](../reference/engines/radiance/models/nemochonk-nano-95b-a7b.md).
Its expert split is 164/164/184. It uses three coupled MTP proposals with block verification.
Both ownership patches ship in serving-core. The original controlled comparison below
uses a different expert split and disables drafting. See the [decision and reproduction steps](../evidence/2026-12-22-nemochonk/README.md).

Use the [plan](../planning/active/run-nemochonk-tp3/README.md) and
[CPU evidence](../evidence/2026-12-21-nck06-tp3/README.md). Both arms use the corrected IQ8R
head conversion with packed MXFP4 experts, exact host transfers, BF16 KV and drafting off.
The first trial requests four slots with a 262,144 token limit and an 8 GiB host pool.
Measure actual pooled tokens, host movement and peak memory before promising any concurrency.

| Rank | Device | Query / KV | GDP heads | [Pair](../../engines/radiance/configs/candidates/nemochonk-tp3-pair.yaml) dense | [Three](../../engines/radiance/configs/candidates/nemochonk-tp3-three.yaml) dense | Shared rows | Whole experts per layer |
|---|---|---|---|---|---|---|---|
| 0 | XTX | 0 / 0 | 10 | 6144 | 4864 | 1536 | 204 |
| 1 | XTX | 0 / 0 | 10 | 6144 | 4864 | 1536 | 204 |
| 2 | R9700 | 16 / 1 | 4 | 0 | 2560 | 1024 | 104 |

The R9700 owns the sparse indexer and draft attention too. Token and vocabulary tables use
the engine's normal sharding. The new `shx` field splits shared rows independently of dense
`ffn`. The two XTX ranks still join collectives when their local attention contribution is zero.
Use even expert counts and positive even GDP shares. A zero GDP share needs further implementation.

### Build and inspect

Run from an isolated checkout. Use an unused run ID and schedule a full build outside other
agents' measurement windows. Set SERVE and ENGINE to the matching serving owner and engine,
MODEL_ROOT to the directory containing the relative model path, and RUN to a new evidence directory.
Keep the experimental libraries with their engine.

```bash
PYTHONPATH=tools python3 -m bigcherry build --lane radiance:stock:linux-radiance \
  --run-id "$BUILD_ID"
mkdir -p "$RUN"
cfg="$PWD/engines/radiance/configs/candidates"
for arm in pair three; do
  name="nemochonk-tp3-$arm"
  "$SERVE" explain "$name" --native-config "$cfg/$name.yaml" \
    --model-root "$MODEL_ROOT" --engine-binary "$ENGINE" --json > "$RUN/$arm.json" || exit 1
  jq '.values | {layout, engine, tuning}' "$RUN/$arm.json"
done
```

### Run one arm at a time

Use a named agent instance and a whole-machine GPU lease. If busy, defer to the holder and queue.
In the leased shell confirm devices and free loopback port 18416 before launching. Export the
variables above and set ARM to pair or three. Use a distinct RUN for each repeat.

```bash
agent-lease status
agent-lease acquire gpu --ttl 2h --est 40m --purpose "Nano TP3 comparison" -- bash
```

Run the following only after successful acquisition, inside the leased shell.

```bash
rocm-smi --showmeminfo vram --showpids
ss -ltn 'sport = :18416'
name="nemochonk-tp3-${ARM:?}"
"$SERVE" serve "$name" --run-dir "$RUN/session" \
  --native-config "$PWD/engines/radiance/configs/candidates/$name.yaml" \
  --model-root "$MODEL_ROOT" --engine-binary "$ENGINE" > "$RUN/server.log" 2>&1 &
owner=$!
echo "$owner" > "$RUN/owner.pid"
# After checking readiness and rank logs
curl -fsS http://127.0.0.1:18416/v1/models
python3 tools/lab/radiance/nck02_control.py 18416 --lengths 8192 32768 > "$RUN/control.jsonl"
# Stop only this foreground owner and confirm its children have exited before leaving the lease
kill -TERM "$owner"
wait "$owner"
exit
```

### Decide what to deploy

1. Check startup ownership and memory. Reject missing rows, unexpected host expert traffic,
   invalid cache groups, diverging collectives or OOM. Compare logits to TP1, including a cache
   resume. Verify drafts off first, then depth three and rejection rollback.
2. Alternate pair and three with matching prompts and seeds. Record at least three repeats,
   accepted wall tokens/s for one and four clients, p95 latency, cold prefill tokens/s,
   draft acceptance, collective time and rank idle time. The control script reports wall rate,
   decode step time and cold first output. Use separate engine counters for prefill.
   Targets are 80 single, 180 aggregate and 2,000 prefill, with stretch goals of 130, 300 and 4,000.
3. Tune GDP, shared rows and expert allocation one at a time. Sweep the RX 6900 XT outside TP
   at off, 2, 4, 6 and 8 GiB only after validating the 768-wide latent gather, expert computation
   and reduction against local execution. Keep it if it improves sustained speed or usable cache
   within the latency budget. Both candidates leave the experimental helper disabled by default.
4. Increase cold fills to 131072 and 262144. Test 1048576 in a separate one-slot configuration,
   then add simultaneous sessions. Reserve room for generated tokens. Validate retrieval near
   the beginning, middle and end, cache resume and sustained generation. BF16 is the reference.
   Native FP8 missed the [quality gates](../evidence/2026-12-21-nck02-tp1-control/README.md).
   Use the experimental mixed-cache path below for BF16 keys with INT8 values. Measure actual
   savings including index and scale storage.
5. Promote a winner only after restart, saturation and same-build quality checks. Retain the
   previous release and config. For rollback, stop the trial owner, verify released memory and
   restore the prior service under its lease. Use the [R9700 control](../../engines/radiance/configs/candidates/nemochonk-r9700.yaml)
   with its matched build for regression checks.

## Sparse Nano mixed cache experiment

Build with `--experiment nck04-sparse-i8` and a new run ID. For initial quality tests,
make a copy of the BF16 trial and change only `kv-cache-dtype` to `bf16_i8`. This format
requires a full 16-head query group on one R9700, with one KV head, a head width of 256
and 16-token pages. TP1 and the two owned TP3 layouts are supported by the experimental
declaration. Check the selected rows for both decode and prefill.

For historical reproduction at depth three, copy the [archived single-slot YAML](../evidence/2026-12-21-nck04-sparse-i8/nemochonk-r9700-1m-bf16i8.yaml.txt)
against [its BF16 control](../../engines/radiance/configs/candidates/nemochonk-r9700-1m.yaml).
Keep the same executable, checkpoint, batch size and prompt lengths. Use a new session
directory for every arm. Discard any comparison that silently reuses a different cache.
See the [preflight and device checklist](../evidence/2026-12-21-nck04-sparse-i8/README.md).

### Reproduce the Nano trials

Set BUILD to the matched build directory and MODEL_ROOT as above. In the leased shell
use a fresh output directory for each mode. The driver checks the resolved ownership,
rank logs and loopback port, saves metrics and stops each session before the next.

```bash
trial=(python3 tools/lab/radiance/nck07_trial.py --build "$BUILD" --model-root "$MODEL_ROOT")
"${trial[@]}" --out "$RUN/check" --explain-only
"${trial[@]}" --out "$RUN/ab" --mode ab
"${trial[@]}" --out "$RUN/ops" --mode profile
"${trial[@]}" --out "$RUN/kld" --mode quality --corpus "$CORPUS"
"${trial[@]}" --out "$RUN/repeat" --mode repeat
"${trial[@]}" --out "$RUN/abba" --mode abba
```

Use a fixed KLD corpus. Quality captures TP1 first with the same engine and head.
Profile runs separate decode and prefill and include profiling overhead. Compare
wall time only across unprofiled runs. See [first activation](../evidence/2026-12-21-nck07-bringup/README.md)
for the limits of the initial sample.

### Experiment with a single Nano helper

Hold the whole GPU lease for starts. A single gfx1030 helper uses head placement.
Use `--mode stats --arm pair --experts 164` for a final TP3 layer map, or
record `expert-stats` on separate calibration traffic. Set HEAT to that file.
Use both decode and prefill, with zero dropped, unmapped or unclassified counts.
The ordering keeps the engine reservation on the XTX ranks and ranks the R9700
trunk experts by increasing heat, giving each populated phase equal weight.
The draft layer stays on the engine.

Get RESERVE from the matching plan's `handoff.placement.engine_resident_units`.
A first run with `--helper-gib 2` and no map uses synthetic ordering and can
supply a starting value. A changed reservation or a mismatched assignment
invalidates the trial. Use the measured value in a fresh directory.

For NCK22 Q use the 16-document corpus and separate same-build native BF16
and IQ8R TP1 recordings. The record command checks live helper traffic.
Score the saved distributions offline.

```bash
"${trial[@]}" --mode helper --arm pair --experts 164 --helper-record \
  --helper-layout "$HEAT" --helper-reserve "$RESERVE" --helper-gib 2 \
  --corpus "$CORPUS" --auto-port --out "$RUN/q"
python3 tools/lab/radiance/nck13_paired.py "$NATIVE" "$RUN/q/ref" \
  --baseline "$TP1" --gate --model-root "$MODEL_ROOT"
```

For a placement diagnostic, `--helper-compare` in helper mode runs off,
2 GiB globally cold and 2 GiB concentrated on the least active layers.
Omit the fixed budget and record flag. This incremental comparison uses
the helper-off arm as its reference. Keep NCK07 qualification separate.

For the idle-cost screen, `--helper-unrouted` spreads experts with zero
observed trunk selections across eligible layers. Use `--helper-layers 39 57 48 52`
to restrict the set and `--helper-mib` for small budgets. Check the sealed
map, actual worker routes and mover counters. Unseen experts can fire on
new traffic. A screen below 3% still requires a separate solo decode check
before promotion.

### Nano placement and long-context checks

Use the same lease and trial array as above. Each command starts fresh owners,
checks the effective settings and verifies the rank spans in the engine logs.
`--auto-port` selects a loopback port per owner. Keep the output directories
unique. The first two arms are always A then B, even with `--mode abba`.

```bash
"${trial[@]}" --auto-port --out "$RUN/matched" --mode abba
for n in 184 194 214 164; do
  "${trial[@]}" --auto-port --out "$RUN/experts-$n" --experts "$n" || exit 1
done
"${trial[@]}" --auto-port --out "$RUN/gdp" --gdp-pair
"${trial[@]}" --auto-port --out "$RUN/shared" --shared-pair
"${trial[@]}" --auto-port --out "$RUN/both" --gdp-pair --shared-pair
"${trial[@]}" --auto-port --out "$RUN/chunk" --chunk 4096
```

The two XTX cards get `--experts` each (default 204), the R9700 gets the
remainder of 512. At 164 each the R9700 holds 184. Check headroom on all ranks.
The two pair flags independently move GDP or shared work off the R9700.
The zero GDP rank contributes zeros to the same reduction and retains minimum
recurrent and convolution descriptors for group numbering. Its GDP projections
and updates are skipped. Single-head V width is 64 and quantization spans are
128-wide, so an odd local head count is unsupported. Use 10/10/4, 12/12/0
or another verified even split. See [initial measurements](../evidence/2026-12-21-nck08-ab/README.md).

Use the packed-cache build for both cache arms. A fixed seed and size produce
the same template and distractors. Compare input hashes. The one-slot probe
reserves 512 tokens inside the window, inserts linked facts at 10%, 50% and
90%, and scores the answer after reasoning. It rejects a cached or truncated
prompt, an incomplete answer or incorrect retrieval. Check the before/after
metrics and engine log for streaming, preemption and host transfers as well.

```bash
for cache in bf16 bf16_i8; do
  "${trial[@]}" --auto-port --out "$RUN/kl-$cache" --mode quality \
    --cache "$cache" --corpus "$CORPUS" || exit 1
  for size in 32768 262144 1048576; do
    "${trial[@]}" --auto-port --out "$RUN/depth-$cache-$size" --mode depth \
      --arm pair --depth "$size" --cache "$cache" || exit 1
  done
done
```

Use `--arm three` for B or omit the flag for both. Repeat with `--draft 3`
only after draft-off qualification. At 1M the trial allows a 16 GiB host
pool. Inspect actual residency before accepting the result. A single retrieval
pass does not establish long-context accuracy or concurrency.

### Isolate the cache and helper effects

Use an identical three-rank control on the same build for each comparison.
The first command records BF16 logits then tests BF16/I8. The second records
helper-off logits then tries 2, 4, 6 and 8 GiB on gfx1030. Each writes
`incremental-gates.json`. Also run the independent `--mode quality` test
against the single-rank BF16 reference before promotion. A good incremental
score can coexist with excessive drift in the three-rank control.

```bash
"${trial[@]}" --out "$RUN/cache-a" --mode cache --arm pair --experts 164 --corpus "$CORPUS"
"${trial[@]}" --out "$RUN/helper-b" --mode helper --arm three --experts 184 --corpus "$CORPUS"
"${trial[@]}" --auto-port --out "$RUN/cold4" --mode load --arm pair --experts 164 \
  --sizes 32768 32768 32768 32768 --output 1536 --interleave 0
```

Inspect the helper worker log and dispatch counters for actual work. The
synthetic heat map selects R9700 experts for a controlled comparison. Measure
a representative heat map before choosing a production budget. For the load
test, omit `--interleave` for the scheduler default. Require simultaneous
decoding and completed replies. The server's advertised slot count alone
cannot establish concurrency. Check for three `Nano resident rank` lines
during startup and zero promotions, demotions and staged transfers at shutdown.
See the [per-rank allocation measurements](../evidence/2026-12-21-nck08-resident/README.md).

Check `max_gap_s` in each client reply as well as the aggregate inter-token
histogram. With interleaving disabled, late clients start sooner but an early
stream can pause while their prompts load. Try `--busy-chunk 512 --interleave 1`
in load mode to limit the size of each mixed prefill step and add a decode
step between chunks. The regular prefill chunk remains unchanged.

For the shared-prefix trial, use a new output directory and append `--reuse`
to the load command. This closes a live stream after visible output, waits for
one server abort and idle counters, then replays the prefix. Each client gets
a different suffix. The shortest prompt has 1024 unique tokens. Check the
recorded cached counts at resume and for every client. A partial checkpoint
hit counts as reuse. Never mix these timings with the cold trial.

### Nano troubleshooting

Use `--experts 154` or `--experts 150` to shift more of the 512 experts
to the R9700. Each share must be even and at least the model's top-k (10).
A faster per-card kernel can change which share works best. See the
[profile and placement data](../evidence/2026-12-21-nck-decode/README.md).
If the R9700 spends most of the measured time in collectives, inspect the
other ranks' longest operations before tuning communication.

A packed cache can pass admission and still fail on short prompts. Check
both complete and partial groups of four sparse slots and test the active
reader against BF16. A repeated fragment to the output limit fails retrieval.
When a helper trial fails before the first request, check the serving
contract for `mxfp4_up` and the measured engine host pool. A plan with a
valid helper topology alone cannot demonstrate remote execution.

### Testing a small expert kernel

Use the serving chain and a checkout containing the pinned Radiance
commit. From the repository root, set `RADIANCE_SRC` to that checkout and
`RUN` to a new evidence directory. The test applies the chain and compiles
a standalone gfx1100 check. Confirm the test ran and the executable exists.
Select a leased XTX by its HIP ordinal for the device step.

```bash
mkdir -p "$RUN"
PYTHONPATH=tools RADIANCE_SRC="$RADIANCE_SRC" NCK_DOT_TEST_OUT="$RUN/dot" \
  python3 -m pytest -q tools/tests/patch/test_nck06_tp3.py -k ownership
test -x "$RUN/dot" || exit 1
agent-lease acquire gpu --ttl 5m --est 1m --purpose "Nano signed MXFP4 device check" \
  --wait -- env HIP_VISIBLE_DEVICES="$XTX" "$RUN/dot"
```

Inside an existing GPU lease, run the device command directly. Expect zero
errors for the finite E4M3 × E2M1 products and both projections. The signed
rows distinguish a clamped square from an ordinary square. Check each
operator against libref too. A graph benchmark may miss an error on a
locally inactive expert. The A/B runner now checks a one-digit response
and normal termination before recording wall metrics. Inspect `answer.json`
if a run stops here. Forced-length generation can hide repetition. Continue
with same-head KL, new cold prompts and concurrent load before promotion.

For `--mode repeat`, compare all 100 pairs of raw token ID and log
probability in `repeat.jsonl`. The chat endpoint can return an empty visible
string for the first reasoning token. Requesting `return_token_ids` keeps
that token identifiable. Require `distinct.txt` to contain 1 for each arm.

For two independent cold million-token contexts, use the load command
with `--sizes 1048576 1048576 --output 1024`. This reserves generation
inside each window. If the sum exceeds `radiance:kv_cache_max_tokens`,
the client records zero qualified sessions and stops before submitting
the prompts. A capacity pass still requires actual overlapping decode,
complete responses, no preemptions and resident experts.

For a repeated comparison, add `--blocks 3` to `--mode abba`. Use
`--auto-port` and a fresh output directory. This starts twelve owners
in three A/B/B/A blocks. After all complete, `abba.json` records each
block's arm averages and paired B minus A differences. A positive difference
favours B for throughput and A for time. The 95% Student intervals assume
independent block averages. With only three blocks, retain the raw timings
and treat intervals spanning zero as inconclusive. The summary requires
three resident mover reports for every owner. Check quality separately.

The [two-session capacity experiment](../../engines/radiance/configs/candidates/nemochonk-tp3-pair-2x1m.yaml)
uses BF16, 204/204/104 experts and a 16 GiB planning host pool. Run it
with `--mode load --arm pair --experts 204 --interleave 0 --sizes 1048576 1048576 --output 1024`.
The owner may reduce the host pool during measurement. Check actual
per-rank residency and cache size. The [device results](../evidence/2026-12-21-nck-frontier/README.md)
include the open numerical gate. Keep this profile out of production.
