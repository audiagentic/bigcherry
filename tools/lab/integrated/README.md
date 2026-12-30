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
