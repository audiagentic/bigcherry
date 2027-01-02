# Hy4.1 integrated experts

Private [ENG39](../../../docs/planning/active/tuning-radiance-engine/ENG39.md)
experiment. A single engine runs three tensor ranks. In the control, one owns
attention and the INT8 KV pool. Trials can split sliding projections,
sliding heads or full-history layers. The other two ranks split draft
projections when drafting is enabled. A separate logical device executes whole experts from each
rank without participating in tensor collectives. No helper process runs.

**Private GPU trials.** The [reviewed control](../../../docs/evidence/2027-01-02-eng39-attention/README.md)
passed a partial-load canary. The standalone broadcast test then
segfaulted in HIP host launch. The replacement links the engine AQL
backend. All three ranks passed bit-exact checks of broadcast and
compact column transfers through 1,024 rows. This checks communication
only. Keep production unchanged.
Three [device faults](../../../docs/evidence/2027-01-01-hy41-fault-window/README.md)
remain unresolved. Two occurred during grouped prompt execution.
The third occurred in `run-norm14`, which used modified FP16 arithmetic
in the registered MoE kernel. The fault reports do not identify a cause.
This build uses the native packed BF16 prompt kernel. Both faulting
variants have been removed. Stop on the first device fault and preserve
the logs.

The [XTX draft and expert transfer trials](xtx/README.md) use separate
lab plugins. The standard lab build below does not enable them.

[Adaptive DBlaze and verification](verify/README.md) describes the
depth sweep, the one-proposal anchor and the optional two-row path.
The additional scheduler and architecture patches are lab-only. Fixed
depth two keeps the same proposal and verification policy.

[Attention projection trials](projection/README.md) cover the R9700
FP8 tile sweep and splitting the gate without moving KV history.

## Build once

From the checkout root, set `lab=tools/lab/hy41`. Use a fresh output
directory, BC-composed Radiance 2.14 sources including the rad0056 KV
row fix, the corresponding CMake SDK prefix and a matching runtime
bundle. Set `ROCM_PATH` and put that SDK's hipcc on PATH. Use the
same FFmpeg development packages as the engine build. Set
`PKG_CONFIG_PATH` if needed. The build also uses a C++20 compiler,
CMake, Ninja, patchelf, Python and NumPy. Use a shared build lease.

```sh
bash "$lab/rebuild.sh" "$src" "$sdk" "$bundle" "$out"
```

The script works on copies, applies the engine and architecture patches,
compiles the supported kernels and checks expert packing against the
native reader. The compiled ISA targets are gfx1201, gfx1100 and
gfx1030. Availability of a kernel for a role still matters. The
packaging check rejects absolute library searches, local build paths
and literal PCI addresses, including examples in diagnostics. Its separate
SDK receipt records the builder's ROCm root for the native SDK check.

## Runtime inputs

The port, host pool, host KV and expert settings in `hy41-shared.yaml`
and `target.json` are examples measured on the trial host. Edit their
staged copies after building for the destination machine.

* Edit `$out/config/hy41-shared.yaml` for the native card roles, model,
  port, power profile, host budgets, cache, batch and speculation.
  The example uses stock power, 1,048,576 INT8 positions shared by up
  to eight clients, 4 GiB of overlapping host KV and RAM Engram.
  Size host pools and reserve against available memory on the destination.
* Edit `$out/dev/experts.json` for the ordered whole-expert counts,
  owner pin count, per-rank cold banks, available memory requirement,
  extra device architecture, pressure step, queues and donor limit.
  `host_staging_mib` adds headroom per rank above measured expert
  spill, bounded by the preferred pool and available host memory.
  `donor_mib` limits spare host space per rank after required spill
  has been covered, regardless of which rank owns KV. Zero uses
  native sizing. The spare device must be unique after tensor ranks are excluded.
  The owner's cold bank can grow with held KV up to the remaining
  bank capacity. Equal floor and capacity keep its size fixed.
* The private attention experiment uses an optional `attention` object
  in that same runtime file. Omit it for the single-owner reduction.
  `broadcast` selects owner publication on single-writer layers.
  `window_heads` assigns 0, 8 or 16 sliding heads to each peer. The
  first rank takes the rest. `layer_pairs` assigns 0–3 pairs of full
  layers to peers in order, starting at layers 1 and 5 and stopping
  before draft taps. Alternatively, `projection_heads` assigns 8 or
  16 gate and output heads to each peer while all window KV stays on
  the first rank. The two head splits are mutually exclusive. Keep the
  drafter off during trunk comparisons.
* Supply the RAM model at the configured filename under `$out`.
  Link the chosen little-endian uint32 heat order at `$out/dev/bin/heat`.
  The map covers 128 layers of 512 experts. Larger priority values
  select colder experts. Reuse a measured map or generate one with
  `helper_seed.py OUTPUT --histogram COUNTS`. The same order selects
  each cold bank and its pinned complement on the projection ranks.

The front checks the selected model directory, the expert and Engram
planes, partition and bank sizes, required files and available devices.
The engine checks the model dimensions and the actual pinned counts.
The extra device handles up to 24 rows per prequeued request. It
processes four routes at a time and returns weighted partial sums for
routes of the same token within each tile. See the [verification and
draft trials](projection/README.md#wide-verification-and-solo-drafting).
Placement, power and model changes require a new start. They require
no recompilation.

## Card-free checks

```sh
ENG33_SOURCE="$src" PYTHONPATH=tools python3 -B -m pytest -q -p no:cacheprovider tools/lab/hy41 tools/lab/integrated
"${CXX:-c++}" -std=c++20 -I"$src/abi" -I"$out/components/serving" \
  -I"$out/components/serving/third_party" "$lab/locked_profile_test.cpp" \
  "$out/front/libbc_yaml.a" -o "$out/check-admission"
"$out/check-admission" "$lab/hy41-shared.yaml" "$lab/target.json" "$out"
```

The admission fixture uses a synthetic inventory and a real model
directory. It tests alternate rank orders, settings, shape and plane
rejections. It cannot establish output quality, speed or stability.

## Model copies and trials

Use `"$out/engram" "$original" "$out/hy41-ram.rad"` only to create
a new private copy from BF16 Engram tables. It converts four tables
to E4M3 with one BF16 scale per row. Keep the original and reserve
space for a full model copy.

To test alternate DFly2.1 weights, run the converter without an output
first. It compares the reference planes with the source model, then
matches candidate names, shapes and dtypes. Adding `--output NEW_FILE`
creates an independent copy and verifies the draft planes on readback.

```sh
python3 "$lab/draft_weights.py" "$stock" "$reference" "$candidate"
```

The [comparison](../../../docs/evidence/2027-01-02-hy41-drafting/README.md)
used cold banks of 20/46/46, with stock or DBlaze proposals gated to
one active sequence. Set `num-speculative-tokens` to 2,
`draft-max-lanes` to 1 and `draft-hybrid` to `"off"` to repeat that arm.
The optional power example belongs in the runtime work root. Use stock
unless explicitly testing the alternative with restoration journaled.

After review, reserve the full device set. Before serving, run
`"$out/check-decode"` on each selected gfx1100 device in isolation.
It compares the integrated decode kernel against scalar products for
one to eight rows and both projection widths. Stop on any mismatch.
For split trials, run `"$out/engine/bin/check-window-pool"` first.
This exercises the native allocator with host-backed pools. A rank
holding only sliding windows must keep the long group's block count
without charging its peer's pages. The test links the engine, which
may enumerate devices at startup.

Run `"$out/engine/bin/check-broadcast"` with the exchange libraries
in rank order. Supply three pairs of device ordinal and plugin path.
Choose each library by the rank's architecture, as in the serving layout. Check every peer and
message shape before loading the model.
Run `bash "$out/serve.sh"` and check serial recall followed by one
four-client recall group before measuring performance.
Check the resolved placement and kernel receipts. For the shared 1M
pool, run `python3 "$lab/check_draft_pair.py" "$launch" "$engine_log"
--placement "$out/dev/experts.json" --depth 0` with the launch and
engine logs. Use the requested proposal depth for draft runs. In a separate shell
use a new results directory for each run, set `port` to the configured
loopback port, and isolate timing with the exclusive build lease.

```sh
mkdir "$results"
python3 "$lab/draft_workload.py" "$results" --port "$port"
python3 "$lab/draft_report.py" --workloads "$results"
python3 "$lab/decode_transfer.py" "$results" --port "$port"
python3 "$lab/traffic.py" "$results"/decode*.before
```

For group runs after workload probes, use fresh single-client writing
prompts 10–12 to avoid prefix reuse. Keep trials 0–2 at four and eight
clients. Read those results with
`python3 "$lab/draft_report.py" --first-single-trial 10 "$group_results"`.
The report checks the trial IDs and engine start across each group.

## Earlier trials

[Revision 84705880d](https://github.com/audiagentic/bigcherry/tree/84705880d/tools/lab/hy41)
preserves the retired build recipes, diagnostics and comparisons.
Use it to interpret older evidence. Do not rerun the faulting kernels.

<a id="expert-placement-and-pre-summing"></a>[Expert placement and pre-summing](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#expert-placement-and-pre-summing)

<a id="grouped-expert-prefill-on-the-xtx-pair"></a>[Grouped expert prefill on the XTX pair](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#grouped-expert-prefill-on-the-xtx-pair)

<a id="large-prompt-batches-on-the-fourth-gpu"></a>[Large prompt batches on the fourth GPU](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#large-prompt-batches-on-the-fourth-gpu)

<a id="locked-four-device-target-eng39"></a>[Locked four-device target (ENG39)](https://github.com/audiagentic/bigcherry/tree/84705880d/tools/lab/hy41)

<a id="single-client-draft-placement-on-four-devices"></a>[Single-client draft placement on four devices](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#single-client-draft-placement-on-four-devices)

<a id="switching-whole-experts-during-a-request-eng37"></a>[Switching whole experts during a request (ENG37)](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#switching-whole-experts-during-a-request-eng37)

<a id="three-card-host-pool-and-kv-pressure-controls-eng37"></a>[Three-card host pool and KV pressure controls (ENG37)](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#three-card-host-pool-and-kv-pressure-controls-eng37)

<a id="xtx-draft-projection-pair-eng37"></a>[XTX draft projection pair (ENG37)](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#xtx-draft-projection-pair-eng37)

<a id="xtx-residency-and-transfer-trials"></a>[XTX residency and transfer trials](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/README.md#xtx-residency-and-transfer-trials)
