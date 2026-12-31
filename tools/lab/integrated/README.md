# Whole-expert placement on shared tensor ranks

ENG29–ENG33, Radiance lab. Can rank-local execution preserve the native control and can a routing histogram improve balance? This isolates the engine's existing MoeQ grouped GEMMs. It does not start helper lanes or replace the standalone executor.

Use Python 3.11+, C++20, the 2.14.0 stock composed source and a private development prefix. Keep all output in a new directory under the lab artifact root. Never replace an installed plugin. Take the build lease for compilation and the GPU lease for serving.

1. With PYTHONPATH set to tools, save the JSON from `python3 -m bigcherry --engine radiance feature-report --inventory --json`. Run `python3 inventory.py REPORT SESSION...` on private native run directories with distinct names. The matrix assigns every catalogue ID a first test and reports receipts separately from qualification. An unrecognized feature requires an explicit assignment.
2. Use the Qwen4 controls described in [the evidence](../../../docs/evidence/2026-12-30-integrated-qwen/README.md). Run `python3 workload.py OUTPUT --port PORT` once per fresh session. For a training histogram, use a TP1 router with both helpers, set handoff.histogram to a fresh private prefix, and use `--train` on a separate start. Check the receipt against model identity and route totals. A histogram from a partitioned router is insufficient.
3. Run `python3 test_placement.py` and `python3 build.py COMPOSED NEW_DIR --split 128 128`. For the experimental ordering append `--heat HISTOGRAM.rank0`. The optional speed integers are relative throughput estimates in rank order. The order is frozen into the architecture plugin. Keep plan.json with the run. Use a separate lab prefix and work root per plugin. Copy the resulting qwen4exp_fp8.so into that prefix's radiance_home/architectures. Match expert-split to the build. Use TP1 without expert-split for a 256-slot control. This experiment assumes the Qwen4 IQ8R model with 40 layers and 256 global experts. Leave drafting off.
4. Inspect map IDs, rank windows, residency, output changes and timing. Compare matching precision and rank geometry. Reordering changes floating reduction order and may change tie-breaking. Reject unexplained differences. No production promotion from this experiment.

Retain for route and placement regression until integrated execution supersedes it. The stock runtime and production layouts are unchanged.

## Single-process control (ENG32)

From the repository root, under a build lease, run
`python3 tools/lab/integrated/embed.py BUILD NEW_DIRECTORY` with a trusted,
complete stock Ninja build from this checkout. Only the new directory gets a
modified runtime. Each worker has a separate library image to isolate its
process-global state. Device selection follows the dense rank in the same
visibility mask. Allocation and route transport still use the original,
disjoint devices and native mailbox. This tests the process boundary alone.

For the R9700 plus two XTX control above, use NEW_DIRECTORY/dev as the
development prefix, set RADIANCE_HOME to its radiance_home, and use its
bin/radiance as the engine binary. Use an empty work root distinct from
stock, GPU lease, stock power, no live moves, no keep-cache or quality mode.
The front still uses separate workers for measurement. During inference check
the engine log for two different worker ordinals in the same PID, prequeue
status, actual expert counts and both stop codes. The front's helper-log
summary cannot report integrated worker state. An unexpected worker exit
terminates the lab engine. Restart with the stock prefix for fallback.
No same-card sharing, restart guarantee, release packaging or production use.

## Shared TP devices (ENG33)

Use the same 32K TP2 control with no helper processes. The engine owns one
copy of each expert, 128 per XTX per layer. Sorted routes, weight handles
and the gather stay on the owning device. Both ranks execute whole experts
and dense projections. No second allocation or host route handoff is needed.
This uses the native rank execution graph, separate from the ENG32 experiment.

Build each schedule into a fresh directory with `build.py SOURCE OUT --split
128 128 --schedule MODE`. Use an independent work root and check both rank
markers in the engine log. For small whole passes of up to eight rows:

* `native` keeps the original interleaved dispatch.
* `down` moves the shared up projection and activation before the routed
  multiplications and keeps the shared down projection in its native position.
* `early` issues the entire shared arm before the routed arm.
* `parallel` puts that arm on lane 1 with GPU event dependencies from the
  router and back to the gather. All reductions remain on the original lane.

The runtime records rank-local passes for replay. No standalone helper prequeue
or second set of expert tables is used. Leave wide and pipelined passes alone.
To check concurrency on a separate eight-session service, enable DFlash2
depth three, draft-hybrid off and checkpoint-draft-window true. Use
`clients.py OUTPUT` with a fresh existing directory. Wall time includes prefill.
Use distinct work roots for each runtime. The tests use synthetic prompts only.

For device profiling set profile-ops true for a separate short run. Feed the
engine log to `tools/lab/hy41/profile_report.py`, then its TSV to
`sync_report.py`. The latter expects one engine per TSV and counts one hc_enter
per step. Lane idle sums include issue delays and time on the other lane.
Overlapping intervals cannot be added to estimate wall time. Use the unprofiled
runs for speed decisions. Set ENG33_SOURCE to the composed tree when running
the host tests to include the schedule ordering check.

For the unequal TP3 comparison, use the same source with `--split 86 86 84`
and the three-card control layout at 32K. Compare native, down and parallel
in separate starts. Run the same prompts before using
`python3 tools/lab/hy41/quality.py --model qwen4 OUTPUT` for twenty short
answers with the first token's five highest scores. Compare token IDs and
scores only within the same placement and precision. For the TP1 helper
control, compare handoff.prequeue off and auto. Inspect both worker logs
for the effective setting. With embedded workers their state lines are
in the engine log and the front end sees no separate worker processes.

### Separate routed lane

`--schedule routed` moves the four IQ8R weight and scale handle tables
to a rank-local executor after graph construction. It checks each handle,
swaps the vectors without copying tensor bytes and leaves residency and
promotion with the engine allocator. For an eligible short step the router
runs on lane zero. A recorded event orders its results before lane one.
The shared FFN stays on zero while the routed products use one. Join
before the gather or any calibration consumer. Wide steps and pipelined
passes borrow those same tables on the ordinary schedule. A failed lane
selection or join fails the step.

Look for the ENG33 routed marker on every rank. Profile separately from
timing. Check the engine's per-op counts for the local scatter and gather,
any mailbox operations and the number of reductions. A local pointer
does not remove the inter-rank sum. The engine still allocates the graph
weights, so this does not prove the zero-engine-expert layout in ENG35.

Use `--schedule inline` for the same four-table handoff without crossing
queues. The original order of the local kernels supplies the dependency,
so there is no extra event pair. The ENG33 tables message shows the
local span and the empty original table after transfer. The exchange of
partial results across tensor ranks is unchanged.

## Checking a device assignment

[device_roles.sh](device_roles.sh) checks two ordered lists of physical
GPU ordinals against the visibility masks. Use a private file with one
line, such as `0,1 2,3` for two tensor ranks and two expert devices.
This check runs in the engine launcher before HIP starts. The first
field must match the tensor group chosen by the native layout. Each
device may appear only once.

* For ENG32 the serving front already supplies both groups. Source the
  script and call `device_roles "$map" complete "$ranks" "$workers"`
  before executing the engine. Use the tensor count after `--eng32`
  and the number of following worker descriptors. Refuse the start
  on error. This mode never changes the front's masks.
* For the private [Hy4.1 plugin](../hy41/README.md#device-roles-and-cache-controls)
  the front admits only the tensor group. The launcher uses `append`
  to expose the separately reserved expert device. This requires
  exclusive use of all GPUs. Never apply it to an arbitrary service.

Device selection and kernel availability are independent checks. For
example, a card may implement the route sender in a standalone check
and still lack a kernel needed for a model's tensor rank.
