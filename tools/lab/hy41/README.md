# HY01 three-card and four-card trial

HY01 owns this temporary experiment. Can two RX 7900 XTX cards and a Radeon
PRO R9700 serve Hy4.1-Flash with a million INT8 KV positions and RAM-resident
Engram tables? The development runtime serves one model. The shared-pool
experiments test up to eight clients.
Keep it out of release bundles. Retire it when the supported lane implements
the split, table format and admission policy, or when HY01 rejects the trial.

## Four-device runtime settings (ENG39)

This is an isolated qualification build. It leaves the installed release,
model and ordinary serving paths unchanged. The native front owns all
device visibility. No engine wrapper or external
worker participates. Keep the tested fallback prefix available.

**Do not launch a prefix built with the experimental XTX prompt kernel.**
That includes the original locked builds. Fixed expert residency did
not prevent a [second GPU fault](../../../docs/evidence/2027-01-01-hy41-recovery/README.md).
Build a fresh prefix. The fallback requires a new qualification run
before any deployment or throughput claim.

Use the BC-composed Radiance 2.14.0 source with the HY01 INT8 group
width fix, its matching SDK and runtime, GCC 14, ROCm 7.2.4 and FFmpeg 6.
Set `ROCM_PATH` and `PKG_CONFIG_PATH` for those installations. The
builder takes a new output directory. Under the shared build lease run

```sh
lab=tools/lab/hy41
bash "$lab/rebuild.sh" --native "$model" "$heat" "$composed" "$sdk" "$reference" "$out"
(cd "$out/dev" && sha256sum -c ../runtime.sha256)
```

Use the stock RAM conversion and trained heat order described below.
The build verifies the model directory, the stock draft planes and the
length of the expert heat file. It does not hash the entire 201 GiB container.
Leave both input files in place during a run. The `--native` option selects
the packed BF16 path. The old `--locked-native` flag is an alias. Edit the layout in
`config/hy41-shared.yaml`, the [expert settings](target.json) in
`dev/experts.json` and power profiles in `work/power-profiles.yaml`
between starts. The same executable reads them at runtime. No layout
name, profile digest or heat order is compiled into it. The runtime
inventory covers program files. It excludes the operator’s settings,
heat file, SDK location and model links.

The single-owner algorithm needs an attention owner and a projection
pair. The native layout selects the tensor group and its ordering on
each machine. The expert role, its free-memory requirement, queue count,
whole-expert partition and cold-bank policy come from `dev/experts.json`.
Each rank owns consecutive groups of four experts, 96 to 256 per rank,
512 in total. The projection ranks may own different numbers. The
example counts are a starting point for qualification. The two cold
banks can differ. The remaining bank capacity belongs to the attention
owner, up to 96 experts per layer per bank. Recheck fit and
correctness on the destination before taking performance measurements.

The private builder needs GNU strip and patchelf. It removes local
search directories and debug paths from its own copies, keeping relative
helper lookup. On the destination, install the corresponding ROCm and
FFmpeg libraries, set the runtime library search path and record the
local SDK root in the external toolchain receipt. Supply the weights
and heat file using local links. No physical PCI address or ordinal
file is needed by the native launcher.

For the 2,750 MHz diagnostic, use the [isolated profile file](power-profiles.xtx2750.yaml)
in an empty trial work root and select `xtx2750` under
`x-bigcherry.power.profile`. Pass `--allow-power-apply` to the native
serve command for that run only. The rule sets only the engine
gfx1100 clock ceiling. Inspect both offsets before launch, require
zero, and verify the cap and unchanged offsets in the power receipt.
Check the journal and restoration on exit. Stop at the first fault.
Keep the [faulting FP16 implementations](../../../docs/evidence/2027-01-01-hy41-fault-window/README.md)
out of this trial. Use packed BF16. For repeated cold retrieval with
`pool_probe.py`, increment `--cycle` after each pass, starting at zero.

Under a whole-set GPU lease, after verifying the runtime, start with

```sh
bash "$out/serve.sh"
```

The loopback endpoint uses port 18417. The R9700 owns the shared
1,048,576-position INT8 pool. Eight clients share that limit. The
XTX pair participates in tensor work and runs its own assigned experts.
The fourth logical GPU runs the cold bank. The front resolves it from
the live inventory, refuses ambiguity or less than 16,300 MiB free
and checks the launch again on replay. Keep all devices reserved until
shutdown. The operator must prevent competing GPU jobs after preflight.

The front uses four HIP hardware queues. Decode graphs
acquire their streams before the first prefill stream. Avoid the
twelve-queue setting, which slowed down both prompt and generation
in the [qualification trials](../../../docs/evidence/2026-12-31-hy41-locked/README.md).
Per-packet profiling stays off. The 17,927 MiB per-rank host hint
settled at 19,470 MiB in two measurement passes on the test host.
Leave the system reserve enabled.

The example policy pins 80 hot experts per layer on the attention owner and
uses one prequeued INT8 bank with pre-summing across all three owners.
Engram stays in RAM. The 4 GiB host KV setting is a budget. The actual
overlap allocation is reported by the engine. Drafting stays off.

Under a quiet measurement lease, start fresh for each test. Use an
unused output path for each request group. Run these from the project
root in another terminal once startup reports ready.

```sh
python3 "$lab/quality.py" "$results/answers.jsonl" --port 18417
python3 "$lab/tool_probe.py" --port 18417
PYTHONPATH=tools/lab/radiance python3 "$lab/growth.py" "$results/full" \
    --tokens 1048576 --warm-tail --restore
python3 "$lab/pool_probe.py" "$results/group4" --clients 4 --total 131072
python3 "$lab/pool_probe.py" "$results/group8" --clients 8 --total 131072 --unequal
```

The full probe seeds an independent conversation, requires a cold
1,048,570-token request and the correct key, checks 128 further
tokens on a warm continuation, then requires measured RAM restoration
of the first conversation. The group probe checks unique keys and
uncached counts. Its requested budgets count output positions too.
Record the actual pool occupancy separately from the sum of requests.
On a separate cold start, repeat a group with `--verbatim` to request
case preservation explicitly. Keep scoring case-sensitive on both
arms. Both phrasings exposed errors in the earlier
build that skipped W4 weight packing. Pass `--ranks 1` to
`pool_probe.py` only for the previous single-rank engine with external
helpers. The default requires all three engine ranks in the response.

Stop the serving front and confirm the engine has exited and all four
devices released memory. To roll back, select the prior prefix and
its own unmodified config, run directory and cache. Never mix engine,
front, architecture or kernel libraries between these builds. Never
replace a release with this directory.

## Layouts

Maintain the model and host settings once in [hy41-shared.yaml](hy41-shared.yaml).
[layout.py](layout.py) uses PyYAML at build time to write ordinary native
YAML into the private output. The existing launch names are unchanged.
The build selects the role to match the compiled architecture.

| Build role | Execution | Layout name |
|---|---|---|
| shared | Three engine ranks | hy41-shared |
| cold | Same three ranks and a separate 6900 XT helper | hy41-shared |
| engine | Same three ranks and an in-process 6900 XT | hy41-shared |
| draft, switch | Draft or occupancy experiment | hy41-shared |
| owner | 32K control with a separate helper | hy41-owner |
| controls | Earlier TP3 or single-engine helper controls | hy41-tp3, hy41-helpers, hy41-1m-512 |

The shared, cold and engine roles keep the same 1M INT8 pool, Engram
in RAM, rank order, stock power and R9700 attention. Only a separate
worker needs a helper manifest. The engine role loads libhyfour and
uses eight slots, port 18417 and the measured host budget. Select
queue and placement in the [engine policy](#expert-placement-and-pre-summing).
Never switch a compiled topology by changing a layout name alone.

## What changes

* The source for all 14 rows in build.py is Radiance 2.14.0
  (9de96b5faed138c869a36611e8f269d229454c4c, Apache-2.0, libr4d).
  The experiment compiles those rows for gfx1100 with BigCherry's
  bc_gfx11_compat.h. The sparse kernel uses the gfx11 scalar wait and a
  single buffer to prevent reuse before reads finish. The R9700 uses its
  existing gfx1201 rows. The RX 6900 XT lacks the required WMMA path.
* tp3.patch assigns 8/8/16 sparse heads and 16/16/32 sliding heads,
  equal FFN widths and explicit weight spans. The layout disables peer
  access and drafting. The base rad0056 fix preserves declared latent
  INT8 row widths. cache_fixture.patch supplies meaningful mixed-format
  cache rows to the kernel checker for one sequence.
* fp8.patch specializes the gfx11 tiled GEMM for the separate device
  code and scale tensors in this model. It removes host probes of device
  pointers. Do not use this library with general packed-plane inputs.
* surplus.patch gives each rank its own residual weight budget after KV.
  host_pool.patch limits preferred pinned memory using the measured spill.
  Both apply only to the isolated trial runtime. Keep the host reserve,
  leave host KV off and check admission on every start.
* engram.cpp changes only the four BF16 Engram tables to E4M3 with one
  BF16 scale per 96-element row. This is lossy. Check quality against the
  original before any promotion. Other tensors keep their offsets.
  No model data is included here.

## Reproduce

Use Linux, ROCm 7.2.4, GCC 14, CMake, Ninja, OpenMP, OpenSSL development
headers, Python 3 and the lane's FFmpeg environment. Set ROCM_PATH and point PKG_CONFIG_PATH at FFmpeg 6 lib/pkgconfig. Use
a build lease. Supply an **already composed** BigCherry 2.14.0 serving-core
source with this revision of rad0056, the build's runtime-prefix SDK,
a local 2140.7.1 reference runtime directory and a new absolute output path
under artifacts/lab. Use a private output directory outside the checkout.
The script copies its inputs and rebuilds the affected targets. Never apply
the patches directly in shared source, model or installed runtime trees.

```sh
lab=tools/lab/hy41
bash "$lab/rebuild.sh" "$composed" "$sdk" "$bundle" "$out"
echo "7db1eebb741c359efbb2ff22c81bca34143941892a07241c76453d5767db570d  $model" | sha256sum -c - &&
  OMP_NUM_THREADS=6 "$out/engram" "$model" "$out/hy41-ram.rad"
```

Use the original Eniga Hy4.1-Flash INT4 container. The converter checks the
pinned directory hash, opens a new output exclusively and commits its header
last. Allow 201 GiB logical space, about 143 GiB on a sparse filesystem.
On failure start again with a new output name. Preserve the original file.

In a GPU lease, serve with `bash "$out/serve.sh"`. Check that the log shows
the expected three ranks and RAM placement. The endpoint is loopback only,
port 18441. From another shell run `python3 "$out/retrieve.py"` after the
settings summary. It prints the response and fails on wrong or warm retrieval.
Use a fresh server for each size. Stop with SIGTERM and confirm session.json
reports stopped and no errors. Work products stay in the output directory.
Reverting consists of stopping this runtime and selecting the stock bundle.

To repeat the gfx1100 reference check on one leased XTX, run the trial's
engine/bin/rad-kbench with the following arguments.

```sh
"$out/engine/bin/rad-kbench" -m "$out/hy41-ram.rad" --home "$out/dev/radiance_home" \
  --kernels libhy41_gfx11:libr3d-bc:libr3d:libgeneric_gfx11:libexchange_gfx11:libref \
  --mm-max-patches 0 --max-ctx 512 --max-tok 8 --max-cases 1 --kv-cache-dtype i8 \
  --op ihc_ --op gate_mul --op engram_ --op mla_ --op attn_kv_sink --op idx_score --op idx_pool_gated
```

The [hardware record](../../../docs/evidence/2026-12-30-hy41-tp3/README.md)
distinguishes allocated capacity from measured retrieval length.

For a numerical spot check, sample.cpp reads the original and converted
payloads independently at the expected offsets. It fails on incomplete
reads, nonfinite values and zero reference energy. Use the same source tree
and pass the original followed by the converted file.

```sh
c++ -std=c++20 -O2 -I"$composed/abi" "$lab/sample.cpp" -o "$out/sample"
"$out/sample" "$model" "$out/hy41-ram.rad"
```

## One R9700 with three expert helpers

The four-card arm keeps all attention, the latent cache and shared layers
on the R9700. Each card executes whole routed experts. Two XTXs take the
head of the remaining order and the 6900 XT takes the tail. The
`helper.patch` allows the worker and memory planner to describe the
unrotated W4A8 planes and adds the unrotated quantisation path on gfx1030.
The regular grouped kernel serves larger batches. For one token the
`helper_w4.hip` kernel reads the same packed weights directly, with two
half waves accumulating each output. Use this only with the HY01 layout
and these per-expert pointer tables. The model, patched engine and
patched helpers must stay together. A stock installation lacks this
combination.

After building in a separate directory, run the following under a lease
covering all four cards. The baseline uses a layer-balanced seed.
The launcher writes its own session and work directories under the lab
output. Stop the launcher before changing any seed.

```sh
"$out/serve.sh" hy41-helpers
```

The trained arm uses a binary rank-0 routing histogram from a separate
training session. The helper seed ranks experts within each layer and
interleaves layers before cutting at the measured card budgets. Replace
the cold seed reference in the private copy of the layout only.

```sh
python3 "$lab/helper_seed.py" "$out/heat/trained.bin" --histogram "$histogram"
sed -i 's/cold.bin/trained.bin/' "$out/config/hy41-helpers.yaml"
```

Run each comparison on a fresh service, setting the same batch limit
of 1,024 on the TP3 copy. Do not reuse a prompt across trials. Use
`--held-out` on both workload calls for the coding check. For the
capacity probe use a separate cold service. It fills 1,048,570 input
tokens and reserves six for the answer.

```sh
for trial in 0 1 2; do
  python3 "$lab/workload.py" decode --trial "$trial"
  python3 "$lab/workload.py" prefill --trial "$trial"
done
python3 "$lab/quality.py" "$out/checks.jsonl"
python3 "$lab/tool_probe.py"
# After restarting
python3 "$lab/capacity.py"
```

For the independent synthetic check, build with the same HIP toolchain
and run the resulting binary once on each helper under the card lease.
The scalar reference uses canonical signed codes, odd and even expert IDs,
and both gate/up and down shapes. This check does not exercise the entire
model or replace the upstream kernel qualification suite.

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx1030 --offload-arch=gfx1100 \
  -I"$out/src/libr4d" -I"$out/src/kernelcommon" -I"$out/src/abi" \
  -I"$out/src/libquant" "$lab/helper_check.hip" -o "$out/check"
ROCR_VISIBLE_DEVICES="$device" "$out/check"
```

For a separate timing build set `HY41_PROFILE_HELPERS=1` before running
`rebuild.sh`. Turn prequeue off for this diagnostic because recording
the pass prevents operation timing. Pass the final worker logs to
`profile_report.py` after clean shutdown. For cumulative engine logs
with an initial table and a final table, `--steady` subtracts the first
table. The peak column remains the highest printed cumulative group
average. Profile clocks add synchronisation and must be kept separate
from the throughput measurements.

## Verification widths and drafting

The direct kernel covers 1–8 token rows on the helpers. For more than
one row, gate/up reads the token from the sorted route index and down
reads the intermediate by route. Shapes outside this contract use the
grouped implementation. Use the same seed across the following trials.

* For two draft tokens set `num-speculative-tokens: 2` and
  `small-lanes: [3, 32]`. Verify the worker log shows both matrix
  widths at three rows. The DFly2.1 head needs at least two positions.
* For the smaller cache change both token limits to 917504. To reclaim
  activation memory at full length, keep both limits at 1048576 and
  change `max-num-batched-tokens` and `handoff.max-rows` together to 512.
* For the BF16 control use the original checkpoint, the same two-token
  settings and RAM placement. Allow for 118 GiB of pinned tables alone.
  Compare `python3 "$lab/draft_probe.py"` on separate fresh sessions
  using the same request order. It sends 40 greedy four-token requests
  and prints the response and proposal counters as one JSON line per case.
  Short requests and adaptive verification change the denominator.
* For the adaptive arm set `draft-window: adaptive`, `draft-coupling: "on"`,
  `draft-verify: traversal` and seven speculative tokens, with small
  lanes of 3, 5, 8 and 32. Inspect the effective settings and check the
  worker logs for the actual verifier widths before interpreting results.

[Hardware comparisons and timing tables](../../../docs/evidence/2026-12-30-hy41-helpers/README.md)
cover only the configurations explicitly recorded there.

Set `HY41_PROFILE_PASSES=1` for the engine time split and enable
`profile-ops: true` on the model. The `HY01 pass` lines give elapsed
device time between the first and last recorded operations in a pass.
Pass 1 proposes and pass 0 verifies. Exclude startup and prefill when
comparing decode times. The profiling synchronisations affect scheduling.

## Full-cache lab setting

Once the trained histogram has produced `heat/trained.bin`, launch
`"$out/serve.sh" hy41-1m-512` inside a four-card lease. This is the
single-engine layout that passed the 1M retrieval probe. It uses two
draft tokens, 512-row chunks, stock power, one client and no host KV.
The two XTX helpers share the hottest helper-owned experts and the
6900 XT takes the tail. The R9700 also executes local experts. Do not
point this layout at the original BF16 checkpoint unless the host has
room for its much larger tables.

## One attention owner and shared TP devices (experimental)

Use a new, private build directory. For the trunk-only 32K comparison set
`HY41_OWNER=172` when calling rebuild.sh. Both XTXs get 172 whole expert
slots per layer before helper assignment. The R9700 gets 168 and owns
all attention heads and paged KV. For the previous 104/204/204 control
use 204. The layout gives the nominal TP widths needed by the stock
parser. The owner plugin overrides both attention splits. Keep the R9700
first because the checkpoint scheduler uses rank zero's window pages.
The helper remains the 6900 XT. Do not install this experimental plugin
or use it for another configuration. The drafter is unsupported here.

The XTX W4A8 kernel uses the same HY41_LOCAL_EXPERTS count as the local
weight tables. The 6900 XT still sees the full 512. When following the
scalar check above, compile the XTX check with the corresponding
`-DHY41_LOCAL_EXPERTS=172` or 204. Run it on each XTX before serving.
The default build and its scalar check still use 512.

Put the converted model in the lab root. Use a training histogram from
the full router to generate heat/trained.bin as above. For the 172 case
`owner_seed.py HISTOGRAM OUTPUT` gives the single helper the coldest
experts of each rank and layer. Use this as a distinct experiment with a
fresh work root. With HY41_OVERLAP=1 the builder issues shared FFN after
publishing the routes, ahead of the routed multiplies and mailbox wait,
only when the shared arm owns its scratch and the step fits one pass.
Check each rank's log for "shared before merge". A compiled option alone
does not prove the arm ran. Keep power at stock and Engram in host RAM.

Keep `per-card-budget: "on"` for the 32K resident arm. Check all three
rank logs for actual slab counts and host-resident weights. The common
budget caps the R9700 at XTX capacity even though it owns attention.
Remove the field for the spill control and the matched overlap trial.

To measure the three engine ranks alone, use the 172 build. In a copy
of the lab layout remove x-bigcherry.helpers, handoff and helper. Keep
the per-card budget enabled. Start with a fresh work directory, recording
the weight spill per rank, the available host memory and system swap
writes. For a 1M capacity screen set both kv-cache-tokens and max-model-len
to 1048576. Verify the actual KV bytes on all three ranks. Alternate three
decode and prefill trials of workload.py before quality.py and tool_probe.py.
Run a separate full-length retrieval before claiming 1M correctness.
An isolated series of short requests benefits from heat learned on earlier
requests and can give much higher decode rates than mixed workloads.

The 1M test with the 172 build initially refused automatic host sizing.
Starting measurement with host-pool-mib 14336 admitted a 20932 MiB pool
per rank on the test machine, but the system wrote to swap. Raising the
reserve to 37 percent refused the layout. Treat these as diagnostics,
not safe memory defaults. Keep the dedicated layout for full-length use.

## Three-card host pool and KV pressure controls (ENG37)

Use the same converted model and runtime as above. Set the following
variables **before** running the rebuild. Each arm needs a separate output.
The 172 and 192 builds have different expert pointer tables on both XTXs.
Use the matching scalar check on each card before inference.

```sh
HY41_OWNER=172 HY41_DONOR_MIB=1536 bash "$lab/rebuild.sh" "$composed" "$sdk" "$bundle" "$out"
```

Link the converted file at `$out/hy41-ram.rad`. Run `bash "$out/serve.sh"`
inside an exclusive timing lease. With a donor limit the builder selects
`hy41-shared.yaml` and requires no helper heat file. Leave the 6900 XT idle.
The R9700 has all the attention and KV, and the three ranks share dense
work and own disjoint whole experts. The launcher's explicit host-pool
value seeds measurement. The engine recalculates placement at startup.
Check the actual rank bytes and the entry for donor headroom in the log.

* `HY41_OWNER=172` gives 168/172/172 experts per layer. The alternative
  `192` gives 128/192/192. Keep the architecture plugin and W4A8 kernel
  from the same build. For separate helper experiments the seed script
  takes the corresponding `--owner` value.
* `HY41_DONOR_MIB=1536` limits extra demotion slots after mandatory
  spill. The admission floor, host guard, KV sizing and expert working
  sets stay intact. Use 512 to reproduce pool-slot refusals. A refusal
  means a candidate move could not proceed, not a failed generation.
* Add `HY41_HOLD_KV=1` to prevent the expert mover borrowing empty KV
  stripes for this 1M control. Check the three log markers. The activation
  arena can still lend space. This only isolates the loss of spare KV,
  so it cannot substitute for a full-context retrieval or decode.
* Keep system swap writes, available RAM, engine swap, direct reclaim
  and allocation stalls under observation from startup to shutdown.
  Compare the mover's slab and host pool refusals on **each** device.
  Use a fresh session for each case and stop if memory pressure develops.

Run one client. For each trial 0, 1 and 2, alternate decode then prefill,
capturing the cumulative stats on both sides of each request. Use an
empty results directory. Run the usual quality and tool checks afterwards.

```sh
for trial in 0 1 2; do
  for phase in decode prefill; do
    name="$phase-$trial"
    curl -fsS http://127.0.0.1:18441/stats >"$name.before"
    python3 "$lab/workload.py" "$phase" --trial "$trial" >"$name.json"
    curl -fsS http://127.0.0.1:18441/stats >"$name.after"
  done
done
python3 "$lab/traffic.py" *.before >traffic.tsv
python3 "$lab/quality.py" quality.jsonl
python3 "$lab/tool_probe.py"
```

Each row covers the whole request, including prompt processing.
`ar_bytes` is logical collective payload. `stream_bytes` is demand from
nonresident expert selections. Neither directly measures PCIe traffic.
The prefill staging and prefetch counts overlap with H2D. Do not add them
again. See the [pressure trial](../../../docs/evidence/2026-12-31-hy41-host-fit/README.md).

## Switching whole experts during a request (ENG37)

These are isolated three-rank trials with one R9700 attention owner, two
XTXs, INT8 KV and Engram in host RAM. They change no installed runtime.
Use the build procedure above with the following additions.

* Set `HY41_OWNER=172 HY41_DONOR_MIB=1536` for 168/172/172 experts.
  Change the owner option to 192 for the 128/192/192 control. Switch
  borrowing off only for a pressure control with `HY41_HOLD_KV=1`.
* Add `HY41_STAGE=1` to try staging on individual cards after pricing
  their KV and lending. Count the bytes actually staged and compare
  full request time. The staging buffer displaces resident experts.
* With owner 172, `HY41_SWITCH_AT=332` changes the owner at position
  332 on each sequence independently. This artificially low cutoff
  exercises both sides in a short forced decode. For a shared pressure
  threshold use `HY41_OCCUPANCY=1 HY41_SWITCH_AT=8` instead. The unit
  then becomes whole MiB held in all KV groups, including retained
  prefixes. Eight MiB is a test trigger, not a tuned threshold.
  Keep the engine and architecture plugin together. The private
  scheduler uses the existing batch plugin words with a format marker
  for the latter mode. A mismatched engine lacks these words and the
  architecture refuses the step.

The switch changes who computes each expert. The ranges of stored
weights are [0,168), [128,340), [320,512). This adds 60 copies per
layer, including both W4 projections. Each local kernel sees a compact
span. Only the two overlapping bands can change owner. Every rank reads
the same routing input, masks nonlocal IDs after global selection and
sorts the remaining IDs before the expert multiplies. The usual heat
mover still handles physical residency. The XTX kernels distinguish
192 and 212 stored experts. This experiment uses no new per-token host
barrier and no separate helper process. A return below the threshold
reverses the switch. There is no hysteresis.

Use a fresh session per arm, setting `max-num-seqs` to 8 and port
18417 on the lab copy for the matched trials. The server must be alone
on the cards. Run the following probes separately for a cold start.

```sh
mkdir -p "$results"
python3 "$lab/matched.py" "$results" --port 18417
python3 "$lab/growth.py" "$results/growth" --port 18417 --tokens 131072 --position 33
```

Compare prompt counts and output token IDs across runs. The grammar
constrains the answer, so equality here is a workload control only.
Check greedy responses separately. Aggregate rates divide all generated
tokens by wall time including prompts. The growth probe requests six
output tokens within the total budget, checks the key and cold prefix
and samples the live counters every five seconds.

For the real crossover, build with normal lending, no extra staging
and `HY41_OCCUPANCY=1 HY41_SWITCH_AT=4096`. On a fresh session run

```sh
python3 "$lab/growth.py" "$results/full" --port 18417 --tokens 1048576 --position 67 --warm-tail
```

This requests a cold retrieval, shortens the prompt at the end only
and generates 128 tokens against the same prefix. It checks usage and
requires a cache hit within 4,096 tokens of the shorter prompt. The
two traces count routed tokens and transfers per rank. Subtract
successive samples to see the change at the threshold. Keep the
[observations](../../../docs/evidence/2026-12-31-hy41-adaptive/README.md)
separate from shorter forced-output trials.

## DFly2.1 on the fixed TP3 control

With `HY41_OWNER=172 HY41_DONOR_MIB=1536 HY41_DFLY=1`, the lab build
selects depth two. Use three ranks and normal lending, without staging
or the ownership switch. Only the R9700 selects draft pages and reads
the sparse latent cache. Both XTXs contribute zero to that attention
reduction. This first implementation still declares full draft
attention weights on each card. The five draft layers split their
9,216-wide feed-forward projections three ways. The draft output and
logit correction follow the explicit vocabulary spans of the trunk,
including for quantized linears. An even split of 120,832 rows would
lose a row. Keep all three ranks in the candidate gather.

Run `workload.py decode --trial N` with N from 0 to 2 and inspect
`timings.draft_n` and `timings.draft_n_accepted`. The ordinary server
also has prompt lookup enabled. These are whole-request proposal counts,
not a drafter-only acceptance estimate. Use `quality.py` separately.

## Cold experts on the RX 6900 XT at 1M

For a fixed-owner 172 build with the same 1M budget, use the cold role.
It adds the same helper settings as the short-context owner control.
Use the cold priority file produced by `owner_seed.py` from the training
histogram as `heat/trained.bin`. Check the final manifest's engine reservation. The helper takes
the front of the list **after** that reservation, which can remove
most of the intended cold experts. The input to the script is a count histogram, not an
already-sorted heat file. Keep prequeue on. Do not combine this with the
overlapping expert ranges. The three tensor ranks are unchanged.

To cap the optional donor headroom on the helper build too, supply
`HY41_COLD_HISTOGRAM` pointing at the binary counts when rebuilding the
fixed 172 control with donor 1536. The build writes the reordered heat
and adds the 6900 XT settings to its private copy of hy41-shared.yaml.
The lab launcher refuses a missing ordering. This is a memory diagnostic,
not a recommendation for latency-sensitive use.

## Next-layer prefetch control

Set `HY41_PREFETCH=1` on the direct-read 172 build with donor 1536,
without DFly or the cold helper. This isolated trial prices and opens
a DMA queue for eligible Hy4.1 TP3 devices and connects the 40 adjacent
routed pairs at declaration. Check for all three rank receipts, active
copy counts and any rest decisions in the engine log. The prediction
gate can park a queue on poor reuse. Do not infer prediction activity
from a zero in the link table or confuse it with helper prequeue.

## Restricting 6900 XT transfers to fewer layers

First run the exact layout and read `engine_resident_units` under
`spec.handoff.placement` in the final native manifest. Supply that count
as `HY41_COLD_ENGINE_UNITS` on the real trial (3,799 here). The seed
writer takes the last N priorities in reverse order and puts them at
the front where the engine will reserve them. It leaves the helper's
target IDs immediately after that prefix. This changes the priority
file only. The runtime still calculates its own reservation. If it
changes, recheck the actual IDs before making a claim about the result.

Set `HY41_COLD_LAYERS=16` or `10` with `HY41_COLD_HISTOGRAM` to
prioritize that many evenly spaced routed layers. At 4,422 expert
slots these groups fit all helper assignments. The other layers can
avoid the mailbox entirely. This is a preference. Additional slots
beyond the group's size will draw from the other layers. Leaving the layer count at 41 and reservation at zero reproduces
the original seed exactly. For a balanced cold run set the measured
reservation and keep all 41 layers.

Use the same training histogram, 1M layout and cold helper as above.
Check actual expert count, remote graph layer count, queue settings
and worker requests. Reducing the number of handoffs makes each one
heavier, since the helper must also run more popular experts.

After the run compare the actual IDs from the final native manifest
with the intended range. Use the original count histogram and the
same owner, reservation and layer count as in the build.

```sh
python3 "$lab/owner_seed.py" "$histogram" "$seed" --owner 172 \
  --layers 16 --engine-units 3799 --verify "$manifest"
```

Verification reads the existing seed without overwriting it. A count
alone can miss a shift in which experts the card owns.

## XTX draft projection pair (ENG37)

The question is whether a pair of XTXs can take the five DFly2.1
feed-forward layers and the draft vocabulary work while the R9700
keeps attention, the sparse cache and the checkpoint schedule. Use
the same FP8 Engram conversion in RAM, stock power, exact wire and
shared 1,048,576-token INT8 pool as the fixed TP3 experiment. This is
a lab build for Hy4.1-Flash with a separate draft output head. It
does not change the installed engine.

Build and start the isolated trial as above. For example, with the
same source, SDK, reference and a new output directory, run

```sh
HY41_OWNER=172 HY41_DONOR_MIB=1536 HY41_DFLY=1 HY41_DRAFT_PAIR=1 \
  bash "$lab/rebuild.sh" "$src" "$sdk" "$base" "$out"
```

The engine world still has three ranks. Draft attention on rank 0
uses the trunk's selections and sparse pages. The residual exchange
still includes all three ranks. For each draft FFN the two XTXs own
the corresponding halves of both stacked gate and up projections
and matching down columns, 4,608 channels each. For the language head
and logit correction output they take vocabulary rows [0,60416) and
[60416,120832). Rank 0 supplies zero to the FFN sum. Its candidate
scores are set below any normal logit. The gather retains the normal
three-rank shape. Each XTX computes the low-rank correction locally,
removing its all-reduce from the proposal loop. The correction output
still covers only the rank's own vocabulary.

To check the serving run use the launch log from bc-serve and the
actual engine log, excluding the sizing passes. Run the constrained
and unconstrained probes from separate client processes in sequence
on an otherwise idle engine.

```sh
python3 "$lab/check_draft_pair.py" "$launch" "$engine_log"
mkdir -p "$results"
python3 "$lab/matched.py" "$results" --port "$port"
python3 "$lab/free_clients.py" "$results" --port "$port"
```

The second probe asks for three 128-token writing trials with 1, 4
and 8 concurrent clients. It rejects short or cached responses. Save
the prompt and completion counts, content hashes, wall time, first
token, decode rates and proposal counts alongside the short greedy
checks. A matching partition receipt checks declarations, not logits.
Compare draft activation and outputs before drawing conclusions.

Use `HY41_OWNER=164` or `184` in that same build to change the
number of whole experts assigned to **each XTX per layer**. The R9700
owns the remaining 184 or 144 respectively. Build each width with
the matching W4 kernel. Check both XTXs with the W4 comparison before
serving. For the three-way draft control use owner 172 and omit
`HY41_DRAFT_PAIR`. For the no-draft control run the pair binary with
`num-speculative-tokens: 0`. Each variant runs one engine without
helpers. The 1,048,576 tokens are one shared pool for up to eight
clients. The engine still declares the draft attention weights on the
XTXs. The R9700 alone executes that attention and holds its KV pages.

[Placement, traffic and client measurements](../../../docs/evidence/2026-12-31-hy41-draft-pair/README.md)
include a separate four-card helper comparison.

## RX 6900 XT inside the three-rank engine (ENG37)

A private Hy4.1-Flash run can use the 6900 XT for individual routed
experts. It starts one engine and zero helper processes. The three
TP ranks retain the fixed 168/172/172 split and the R9700 owns all
attention and the shared 1,048,576-token INT8 pool. These controls keep drafting
off. The build uses the previous draft-pair binary configuration to
match the depth-zero baseline. The fourth device has no dense or
attention work, TP rank, KV allocation or collective participation.

This experiment needs the **whole four-card lease** even though the
front lists three devices. Its private launcher adds the fourth card
only for the admitted engine and its sizing starts. Set the private
`dev/bin/devices` file before starting. Its two fields are the ordered
physical ordinals for the tensor group and the expert-only device.
The legacy launcher has no default physical card order. Create its map
from the destination inventory before using that launcher. Keep the
native `x-bigcherry.ranks` consistent. A mismatch, duplicate, missing
field or unexpected logical mask stops the launch. The external-worker
controls take their groups from [helper-roles.yaml](helper-roles.yaml).
The serving front does not budget the extra device. Use stock power,
a dedicated lab output and a free loopback port. Do not install it.

Supply the exact FP8 Engram RAM conversion and the 65,536-entry
uint32 priority order from `helper_seed.py` with a trained histogram.
The fourth device reads the same model as the primary. It checks the
converted header digest before following expert offsets. Its direct
reader must convert both signed I4 code planes to the native 16 by 64
fragment order before upload. BF16 scales stay in file order. Rebuild
any older four-device trial before using its outputs for comparison.

The locked build compares all bytes against the native loader on
the host before writing the runtime inventory. Run `"$out/check-weights"`
to repeat that check under a shared build lease. The HIP check below
now starts from the file nibble order too. For a separate trial use
the normal inputs and a new output folder.

```sh
HY41_OWNER=172 HY41_DONOR_MIB=1536 HY41_DFLY=1 HY41_DRAFT_PAIR=1 \
  HY41_FOURTH=int8 HY41_FOURTH_MODEL="$model" HY41_FOURTH_HEAT="$heat" \
  bash "$lab/rebuild.sh" "$src" "$sdk" "$base" "$out"
```

Under the card lease, first run the standalone channel and dot-product
check, then start the lab server. For a controlled comparison keep the
same port, prompt order and temperatures and restart between policies.

```sh
(
  set -eu
  source "$out/dev/bin/device_roles.sh"
  export HY41_EXPERT_COUNTS=168,172,172
  read -r tensor expert < "$out/dev/bin/devices"
  export ROCR_VISIBLE_DEVICES="$tensor" HIP_VISIBLE_DEVICES=0,1,2
  device_roles "$out/dev/bin/devices" append 3 1
  "$out/fourth_check"
)
bash "$out/serve.sh" hy41-shared
```

For the original R9700 control the first three fields in `dev/bin/policy` select the activation path, the
minimum number of cold experts assigned per layer and the held KV
MiB per additional expert. Set them only while stopped. For example,
`fp8 8 96` keeps the model's activation codes. `int8 8 96` converts
only the selected gate inputs and quantises the clamped activation
for the down projection to signed INT8. Weights stay signed W4.
`replay 8 96` additionally replays transfers and kernels together
for four or five routes. Other sizes use immediate submission. The
check times both methods for every size from one to eight routes.

The original policy reserves 96 cold copies from rank zero per routed layer
on the 6900 XT. The assignment for a batch is the coldest
`min(96, floor + held_MiB / step)` using integer division. The KV
counter sums actual held pools across sequences. The resident copies
remain fixed while responsibility moves both ways. The primary
retains local fallback access and continues to lend unused KV space.
Passes larger than eight rows stay local.

The route kernel publishes just the selected 1,536 activation bytes
and 12 group scales per route plus metadata, then the primary sorts
its remaining routes. The fourth device runs both projections and
the clamped activation while the primary does local work. It returns
one BF16 row per route. The join restores each row to a free slot and
sets the original gather mapping. A single model and ordered stream
are required. A stalled active request fails the lab process since
its routes have already been removed from the local computation.

[Trial data and limitations](../../../docs/evidence/2026-12-31-hy41-fourth/README.md)

### Fourth-card prequeue and route splitting

Use `queue 8 96` for one prequeued stream or `split 8 96` for two.
Use `int8 8 96` for host submission. The first number sets the
minimum cold experts per layer. The second is the KV step in MiB. Check
the 6900 XT launcher under the same full lease with all three modes.

```sh
for lanes in 0 1 2
do
  ROCR_VISIBLE_DEVICES=2,0,1,3 HIP_VISIBLE_DEVICES=0,1,2,3 \
    "$out/fourth_check" "$lanes" || exit 1
done
```

These modes reuse the native helper weight claim and device publication
operations. Each stream owns private scratch and the two streams share
one stable bank of expert weights. A bounded device wait is followed by
an input copy, the same three INT8 kernels and a completion kernel. Idle
graphs return without publishing. The worker drains its stream before
releasing its claim. After 40 ms without work it sleeps between host
polls until a request arrives.

Each tile carries up to four selected routes. The two-stream policy
gives the first lane the whole request below four routes. From four
upwards it assigns half to each lane, with an odd extra route on the
first. Each writes a disjoint range of the result. Only the final tile
publishes completion. Local and fourth-card experts run between route
publication and the original gather. The primary waits for every
participating lane before it can reuse the channel. No next-layer
activation is predicted.

`HY01 queue` samples give cumulative calls, routes, calls already
waiting on the GPU at publication, split calls and tiles per lane.
`HY01 fourth primary` counts the requests ready at the
first poll and gives the mean interval between send and join, and
the mean time spent checking and waiting. Its counters travel with
the next request and use the clock of the publishing rank.

### Expert placement and pre-summing

Use the same engine layout and build for every row. Only change the
one-line policy while stopped. The two numbers set the cold floor
per rank and the held KV MiB per additional expert.

| Policy | 6900 XT copies per layer | Streams per rank | Results |
|---|---|---:|---|
| `queue 8 96` | 96 from R9700 | 1 | One per route |
| `queue 8 96 all` | 32 from each TP rank | 1 | One per route |
| `queue 8 96 all+sum` | 32 from each TP rank | 1 | Weighted partials |
| `split 8 96 all+sum` | 32 from each TP rank | 2 | Independent queues |
| `sync 8 96 all+sum` | 32 from each TP rank | 2 | Paired projections |

`sync` keeps one prequeued graph per owner. After a single receive,
a HIP event releases the second stream to compute rows 4–7 while the
first computes rows 0–3. Each checks the actual row count. A second
event joins the projections before one weighted return and one
completion signal. No cross-rank barrier is added. Each graph replay
handles up to eight routes in two four-route tiles.

Each owner sends its own routes over a private channel. Model expert IDs
0–167 belong to the R9700, 168–339 and 340–511 to the XTXs. Within
each range the heat order selects 32 cold experts per layer for the
same fixed total of 3,936 copies. Each rank assigns at most those 32.
KV pressure changes which copies execute. The original weight tier
retains fallback access for large prefill and low-pressure steps.

The 6900 XT sums only routes belonging to the same token on the same
rank, lane and four-route tile. It multiplies each BF16 result by its
original FP32 router score, accumulates in FP32 and rounds once to BF16.
The native gather receives the partial in the first slot at weight one.
Unused slots remain masked. Singletons keep their original score and
output. Tile splits may return multiple partials for the same token.
This changes rounding order and requires a quality check.

For a hardware check under the whole-card lease, run the weighted
reference test for the R9700 and both XTX producers before serving.

```sh
for rank in 0 1 2; do
  ROCR_VISIBLE_DEVICES=2,0,1,3 HIP_VISIBLE_DEVICES=0,1,2,3 \
    "$out/fourth_check" 1 sum "$rank" || exit 1
  ROCR_VISIBLE_DEVICES=2,0,1,3 HIP_VISIBLE_DEVICES=0,1,2,3 \
    "$out/fourth_check" sync sum "$rank" || exit 1
done
printf '%s\n' 'queue 8 96 all+sum' > "$out/dev/bin/policy"
bash "$out/serve.sh" hy41-shared
```

In the log, `owner` is the logical rank. For each lane, subtract
`returns` from `routes` and multiply by 3,072 to count saved output
payload bytes. Both counters are cumulative. [Measured results](../../../docs/evidence/2026-12-31-hy41-sums/README.md).

### XTX residency and transfer trials

Use the same four-card build and engine layout. These policies keep
prequeue, local computation during the fourth-card pass and weighted
returns. The floor and growth interval now apply only to the
R9700. By default each XTX offloads its coldest 36 experts per layer
for groups of up to eight rows. Both XTXs retain access to every weight for larger prompts.

| Policy | Local placement on each XTX |
|---|---|
| `queue 24 96 xtx` | Native heat policy, no pins |
| `queue 24 96 pinned` | Pin the complementary 136 experts per layer |
| `queue 24 96 fixed` | Same pins, skip background XTX swaps and fills |
| `queue 40 96 pinned` | Same pins, 40 active R9700 copies per layer |
| `queue 40 96 fixed` | 40 active R9700 copies and fixed local pins |
| `queue 24 96 pinned 1` | Also pin every expert of the first routed layer on its TP owner |

The last number is optional on `pinned` and defaults to zero. It
counts full routed layers from the beginning, numbered 1 through 41.
At a count of two, for example, the R9700 must pin 336 experts and
each XTX must pin two complete layers plus its hot set on the other
39. For that trial set the per-XTX count to 38 to free the extra XTX slots.
Check the three `HY01 first rank` lines. The planner verifies each
required unit in VRAM and refuses an incomplete set. Routing to the
6900 XT is unchanged to isolate prefill residency. The planner and
fourth device must read the same immutable priority order.

KV occupancy changes the active width on the R9700 only when its
floor is below the bank capacity. Keep the model and priority inputs unchanged
throughout a run.

The native launcher reads the two equal XTX counts in
`cold_experts_per_layer` at startup. The older wrapper reads
`dev/bin/expert-count`, initially seeded from `HY41_XTX_COLD`.
Each XTX contributes 36 to 46 copies per layer. The RX 6900 XT holds up to 112 copies per layer,
so the upper bound on the R9700 floor is 112 minus twice that setting.
For the XTX policies the R9700 bank has 32 slots, raised to the floor
if larger, then limited to the remaining capacity. This is a lab
bound for this hardware. Verify free VRAM during loading and serving.
For broad staging set `HY41_STAGE=1 HY41_XTX_COLD=38`. The selective
build uses `HY41_STAGE=selective HY41_XTX_COLD=36` with the pinned
policy. It keeps the R9700 on direct reads. Each XTX spends 96 MiB on
a staging ring and considers the twelve hottest experts outside the
pinned set at each layer. The other expert addresses and the reader
dependencies are unchanged. Use `HY41_STAGE_TIMING=1` with either
staging build for a separate timing probe. The launcher enables
`RADIANCE_AQL_PROFILE=1` and device events bracket the wait on
the compute stream. Discard a trace with all times zero. Sum `HY01 stage wait` milliseconds
by rank over the same prompts. This includes event overhead and omits
any time hidden by earlier work. Never sum simultaneous ranks as wall
time. Leave timing off for the concurrency trials.

To isolate lookahead, rebuild with `HY41_STAGE=window3` and then
`HY41_STAGE=window10`. Both consider the same two experts just below
the pin threshold. Both keep the same 96 MiB ring. The second paces
layer 12 from layer 2 and allows up to ten layers of lead, including
the first layers of a continuing prefill chunk. Earlier readers' free
events still protect every reused span. The stager can skip a unit
that is already resident. It makes no copy back to host when reusing
a span.

For the separate prefill comparison run the three requests below
on each timing build and on a fresh direct-read control. For the
latter also set `export RADIANCE_AQL_PROFILE=1` inside the private
launcher before starting the engine. Use the same
`queue 24 96 pinned` policy throughout.

```sh
python3 "$lab/workload.py" prefill --port 18417 > "$results/pre0.reply"
python3 "$lab/workload.py" prefill --trial 1 --held-out --port 18417 > "$results/pre1.reply"
python3 "$lab/workload.py" prefill --trial 2 --port 18417 > "$results/pre2.reply"
```

For separate next-layer prediction set `HY41_PREFETCH=1` on the original 36 build.
For a draft trial build with `HY41_XTX_COLD=44` and change just
`num-speculative-tokens` to 2 on the generated engine layout.
The drafter bypasses routed experts. Verification runs the trunk.
At eight clients and two proposals its passes can contain 24 rows.
To route these on the 6900 XT, rebuild the architecture, channel
and device test together with `HY41_FOURTH_ROWS=24`. The default
eight-row control keeps wider passes entirely on the three owners. Verify the two vocabulary ranges
and single KV owner with `check_draft_pair.py`.

Check the order on a host without a server using the same bank size
as the running engine.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -O2 \
  "$lab/fourth_order_test.cpp" -o "$out/order_check"
HY41_XTX_COLD=36 "$out/order_check" "$heat"
```

With the server isolated, use a fresh results directory per policy.
Keep the input order for comparison. Snapshot collection happens
outside the timed groups. The last probe samples an extra writing
group to isolate decode and fails if no stable interval is found.

```sh
set -eu
mkdir "$results"
for i in 0 1 2; do
  python3 "$lab/workload.py" decode --trial "$i" --port 18417 > "$results/write$i.json"
done
python3 "$lab/quality.py" "$results/quality.jsonl" --port 18417
python3 "$lab/draft_probe.py" --port 18417 > "$results/draft.jsonl"
python3 "$lab/matched.py" "$results"
python3 "$lab/free_clients.py" "$results"
python3 "$lab/workload.py" prefill --port 18417 > "$results/pre0.reply"
python3 "$lab/decode_transfer.py" "$results"
python3 "$lab/traffic.py" "$results"/*.before
```

[Measured transfers and limitations](../../../docs/evidence/2026-12-31-hy41-transfer/README.md).

### Large prompt batches on the fourth GPU

This opt-in HY01 experiment extends the engine path above. It does
not start helper processes. Use an exclusive four-card lease for the
device checks and a quiet host for comparisons. Keep the same model,
heat, card order, power profile and build inputs throughout.

```sh
HY41_OWNER=172 HY41_DONOR_MIB=1536 HY41_DFLY=1 HY41_DRAFT_PAIR=1 \
  HY41_FOURTH=queue HY41_FOURTH_ROWS=1024 HY41_XTX_COLD=39 \
  HY41_FOURTH_MODEL="$model" HY41_FOURTH_HEAT="$heat" \
  bash "$lab/rebuild.sh" "$src" "$sdk" "$base" "$out"
for rank in 0 1 2; do
  ROCR_VISIBLE_DEVICES=2,0,1,3 HIP_VISIBLE_DEVICES=0,1,2,3 \
    "$out/fourth_check" 1 sum "$rank" || exit 1
done
# Enable timestamps on the private engine launcher for these trials.
sed -i '2i export RADIANCE_AQL_PROFILE=1' "$out/dev/bin/radiance"
printf '%s\n' 'queue 34 96 resident' > "$out/dev/bin/policy"
bash "$out/serve.sh" hy41-shared
```

The `prefill` layout inherits `engine` and changes the batch limit
to 1,024. Drafting stays off. The 1M INT8 pool belongs to the
R9700. All owners retain their local fallback. For 39 cold experts
per XTX per layer, the fourth GPU has room for up to 34 from the
R9700. The `resident` policy requires the hottest 80 per layer on the
R9700, pins the remaining 133 on each XTX and suppresses XTX heat
swaps. The R9700 mover can still lend unused KV space to other experts.
The policy refuses to start when a required pin cannot fit.

Up to eight rows use the existing prequeued decode path. Under
`resident`, steps with 9 to 256 rows retain the three-rank path while
the activation arena can still lend memory to experts. Larger steps
up to 1,024 rows use the new prompt channel. Under `pinned` this
channel starts at 9 rows. Each rank groups routes by weight and sends them
to a separate stream on the 6900 XT. The GPU reuses the existing weight
bank. It executes up to 1,024 routes per transfer, returning a BF16
vector per route for the native weighted gather. At most 4,096 slots
per owner and layer move. Excess routes stay in the local scatter.
Prompt and decode channels have separate buffers. Read the periodic `HY01 prompt sample`
lines for each owner. The wait is measured on the producer at the gather.

For the `tuned1024` trial, keep the same 39-slot build and policy.
Run `python3 "$lab/helper_seed.py" "$out/warm.bin" --warm-fourth "$heat"`
and use that file as the private launcher's `dev/bin/heat` link target
before starting. This exchanges eight experts per XTX per layer with
the 6900 XT. Keep the original seed for the control.

For the fixed-bank comparison, use 44 cold experts per XTX and
`queue 24 96 pinned`. Compare builds with `HY41_FOURTH_ROWS=8` and
`1024` using identical 1,024-token batches. For the 8-row build,
render `python3 "$lab/layout.py" prefill "$out/config"` before starting.
Use the three uncached prompts above, then quality, draft_probe,
matched and free_clients in that order. Report total input tokens
divided by total prompt time. Measure decode separately.

[Results and limitations](../../../docs/evidence/2026-12-31-hy41-prefill/README.md).

### Grouped expert prefill on the XTX pair

**Card trials suspended after the third device 2 fault.** The following
commands document prior trials. Keep the private native build offline
pending investigation. The retained arithmetic patch uses packed BF16.
The normalized FP16 engine trial faulted on the registered path.

The private `xtx_prompt` WMMA kernel is disabled. The builder rejects
`HY41_XTX_PROMPT=1` before reading model files or creating an output
directory. Its header also blocks direct compilation. Do not run old
binaries or the former grouped HIP test.

For the 172-expert XTX ranks, the lab plugin still serves supported
W4A8 calls with up to 128 routes (eight tokens at top-16) through
`direct`. Larger calls go to `r4d_rad_moe_gemm_w4a8`. The four-device
control keeps the trained hot-first order and fixed XTX residency.
The R9700 and the expert-only GPU keep their original roles.

For a diagnostic build, replace `--native` with `--locked-trace` in
the build command above. Keep the resulting process logs private. They
include virtual addresses. This uses the fallback products, disables
tape replay on the two observed ranks and copies the four weight pointer
tables on the issuing stream before and after each large projection.
At the step boundary the host compares all 344 entries with the bindings
used for that launch. It also replays the historical wave selection from
the captured offsets and sorted routes. The last offset counts live
routes. A partial final tile and rows masked for other owners must still
cover the entire output once. An allocation serial of zero means the
ordinary AQL allocation map could not establish the span. Check both
ranks and both widths. An empty trace proves nothing.

These snapshots cannot rule out a transient change between copies,
an address fault within an instruction or an error specific to the
withdrawn binary. Discard diagnostic timings.
Run `python3 "$lab/watch_summary.py" "$engine_log"` to produce counts
without exporting addresses. The `unknown` and `outside` columns count
unverified tensor and active weight spans respectively.

Run the host monitor test with a C++17 compiler. For a separate arithmetic
trial build another prefix with `--locked-native`. Before serving with
it, compare both registered functions on **each** gfx1100 device under
lease. The test compares all BF16 words for both widths, seven batch
sizes and full or partial routing, and checks repeatability with fresh
output canaries. A difference fails the test even when small.

```bash
c++ -std=c++17 -O2 "$lab/pointer_watch_test.cpp" -o "$tmp/host-check"
"$tmp/host-check"
s="$out/src"
hipcc --offload-arch=gfx1100 -O2 -std=c++17 -I"$s/abi" -I"$s/libr4d" \
  -I"$s/kernelcommon" -I"$s/libquant" -I"$s/libgeneric" \
  "$lab/prefill_check.hip" -ldl -o "$tmp/prefill-check"
plugin=dev/radiance_home/kernels/libr3d-bc.so
ROCR_VISIBLE_DEVICES="$card" HIP_VISIBLE_DEVICES=0 \
  "$tmp/prefill-check" "$out/$plugin" "$candidate/$plugin"
ROCR_VISIBLE_DEVICES="$card" HIP_VISIBLE_DEVICES=0 \
  "$tmp/prefill-check" "$out/$plugin" --checked-tiles
```

The second invocation tests the withdrawn wave arithmetic in a separate
diagnostic kernel on synthetic allocations. It checks a redundant
dispatch record, expert pointers, offsets and activation indices before
using them. Deliberate record, offset, table and route disagreements
must each raise their own error. This kernel is never linked into the
engine. The check does not reproduce the service's queue or timing.

For the rounding comparison, keep the synthetic inputs and the reference
plugin fixed. Rebuild the standalone program above with the extra flags
`-ffp-contract=off -DHY_MATH_STEP=N`, then run `--checked-tiles` on each
XTX. The first flag matches the service plugin. The standalone compiler
defaults allow a fused multiply-add when folding the scales. Steps are
cumulative. The first four are diagnostic comparisons and can exit
with `FAIL output`. Record the count in column five only if all 28 cases
completed. Any other failure stops the trial.

| N | Change to the guarded calculation |
| --- | --- |
| 0 | Keep the running FP32 sum inside the FP16 matrix instruction |
| 1 | Start each 16-product instruction at zero and add its FP32 result separately |
| 2 | Take four-element groups in order 0, 2, 1, 3 on both operands |
| 3 | Restore the activation exponent before the multiply instead of at scale application |
| 4 | Use BF16 operands with the same FP32 accumulation |

Only the registered plugin comparison qualifies a private engine trial.
An exact standalone diagnostic does not clear the withdrawn kernel.

Use the private launcher's queue timestamps as above. Start each
layout on a fresh service, power at stock, draft off, port 18417.
With the whole host reserved for timing, run the same three long
uncached prompts, then the following in order in a new result folder.

```sh
python3 "$lab/quality.py" "$results/quality.jsonl" --port 18417
python3 "$lab/draft_probe.py" --port 18417 >"$results/draft.jsonl"
python3 "$lab/free_clients.py" "$results"
python3 "$lab/free_clients.py" "$results" --prefill
```

The last command submits 1, 4 and 8 simultaneous requests with
distinct prefixes. Each group asks for one output token per request.
It counts all input tokens once over the wall time until the last
reply. The writing groups count generated tokens over group wall time,
including their short prompts. Keep the separately instrumented
per-operation profile out of these timings.

### Device roles and cache controls

The tensor group uses logical ranks 0 through 2. The fourth logical
device consumes expert routes. The attention owner remains rank zero.
These roles follow the model partition. Neither the brand nor the
physical ordinal assigns a role. The signed four-byte product uses
the target ISA's dot instruction. The plugin checks that the selected
expert device has compiled projection kernels before loading weights.

Use the device-map procedure above with `fourth_check 1 sum 2` in
the 1,024-row build. This sends from the third logical rank to the
expert device and checks both large prompts and queued decode. Swapping
the final two physical devices tests the opposite direction. A full
tensor rank additionally requires the model's dense, attention and
exchange kernels and enough memory.

Run `python3 "$lab/layout.py" prefill "$out/config" --trial tuned`
to materialise the exchange pin. Select `overlap` for the 4 GiB RAM
trial, or `draft2` or `draft4` on the matching draft builds below.
Each writes the same private `hy41-shared.yaml` before startup.

For the tuned trial keep `queue 34 96 resident` and set
`x-bigcherry.tuning.tune-pin` to
`all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1`.
Measure the same kernel without the pin as a separate control.
For the RAM trial set `x-bigcherry.memory.host-kv-mib` to `4096`
and `models.hy41.kv-cache-method` to `overlap`. Use
[cache_restore.py](../radiance/cache_restore.py) for the separate
capped eviction test. Keep full-size throughput and capped restore
evidence separate.


### Single-client draft placement on four devices

Use a new fallback build with `HY41_XTX_COLD=46`. Keep
`HY41_DRAFT_PAIR=1` for the split projection build. For a second
output directory, replace that variable with `HY41_DRAFT_RANKS=1`.
Leave `HY41_DFLY=1` in both builds. Both keep the draft attention
and the 1M INT8 pool on logical rank zero. The split build divides
the feed-forward and output projections between ranks one and two.
The local build runs all five draft blocks and the whole head on
rank zero. The other ranks participate in the final candidate gather.

Use the same exchange pin and 1,024-row batch for both. Set host
KV to zero for this comparison. Write `queue 20 96 fixed` to the
private policy file for 20 / 46 / 46 cold experts per layer on the
expert device. This pins 126 per layer on each projection rank and
lets the attention owner move experts as its KV fills. In
`models.hy41`, set the following fields together.

```yaml
num-speculative-tokens: 2
draft-max-lanes: 1
draft-hybrid: 'off'
```

Use depth zero without the two draft options for the paired control.
Repeat with depth four for the longer block. Check the actual split
before timing with `python3 check_draft_pair.py LAUNCH ENGINE_LOG
--depth 2` (add `--local` for the single-rank build). Use the
corresponding depth in each case. Compare both uncached prompts
and writing with [free_clients.py](free_clients.py). Inspect
proposal and acceptance counts for each load. A group can still
draft while only one request is decoding.

Use `python3 draft_report.py --workloads CONTROL PAIR` for the single-client
`draft_workload.py` runs. This reports each kind of text separately. The
first token belongs to prompt evaluation. Divide the remaining output
by the measured decode steps to see how far each step advanced. Compare
that with time per step, since a longer draft also costs more to verify.

Run `python3 draft_report.py CONTROL PAIR LOCAL` with each arm's
output folder to print aggregate rates, pooled acceptance and
mean decode step time. This needs all three trials at each load.
The step time includes verification and scheduler work.

To test the effect of pinning the attention owner's hottest 80 experts
per layer with the two-token split, use the same binary and layout
and write `queue 20 96 resident` to the policy file. Require the
engine log to confirm 3,280 resident experts on the owner. The local
drafter may leave too little room for these pins.

### Draft acceptance by workload

Use the [four-device draft procedure](#single-client-draft-placement-on-four-devices)
with TP2 projections and `queue 20 96 fixed`. Start once for each
case, with an empty prefix cache. Use `--trial tuned` for depth zero.
For depth two use `--trial draft2`. To test the native seven proposals
change only `num-speculative-tokens` in that layout to 7. In a separate
seven-token run add `draft-window: adaptive` to the same model section.
Keep `draft-hybrid: 'off'` and `draft-max-lanes: 1` on draft runs.
At each start use an empty results folder and run
`python3 "$lab/draft_workload.py" "$results"`. The three repeats
rotate writing, maths, Python and copying. The output holds hashes
of the text, request counts and timings, and engine snapshots.
Use `traffic.py` on the `.before` files for the per-rank deltas.

The optional candidate uses a **separate** model directory. The
[converter](draft_weights.py) accepts only the pinned HY01 RAM model,
the original [Tencent INT4 draft shard](https://huggingface.co/tencent/Hy4.1-flash-INT4/blob/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model-00132-of-00132.safetensors)
and [DBlaze V3](https://huggingface.co/nxtlvltech/DBlaze-FT-Hy4.1-Flash/blob/f1a8b9e82c3ed3a0f9a51d57c5540f894ed1c78d/dfly21.safetensors).
Supply the two local shards after checking the model terms. The script
checks both SHA-256 values. Omit `--output` to validate the stock
conversion and count changed planes without copying the full model.

```sh
python3 "$lab/draft_weights.py" "$stock/hy41-ram.rad" \
    "$tencent/model-00132-of-00132.safetensors" "$candidate/dfly21.safetensors" \
    --output "$private/hy41-ram.rad"
```

Allow 201 GiB of free space for the new container. Launch with
`--model-root "$private"` and verify the resolved path in the
native manifest. Keep the original shared model and external expert
bank unchanged. The private file retains the stock directory, so
identify it by its separate path and conversion receipt. Never distribute
it or treat it as the original checkpoint.
