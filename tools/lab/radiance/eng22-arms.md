# ENG22 paired drafting checks

Use one installed release and one checkout for CONFIGS. The heat files
come from the heat folder next to production. Without CONFIGS the script uses
RELEASE/configs, which releases without embedded layouts lack.
Each launch verifies sufficient slots before submitting a round. Compare expert
placement, host pool and KV capacity between the measured plans before interpreting
timings. Discard pairs with differing placement or budgets.
Keep the release, stock power, CPU load, model store, request order and port fixed.
Each command below is one fresh managed launch. Use separate leases and output
directories for A1, B1, B2, A2. Use one private STATE per layout and arm across
repeats. Keep first-time planning outside throughput. Reject an arm on startup
refusal and retain its session log. Never lower context or slots to make it fit.

```bash
# Set RELEASE to the installed prefix and BC_MODEL_ROOT to the model store.
export RELEASE BC_MODEL_ROOT
export CONFIGS="$PWD/layouts/radiance/production"
layout=glimmer15-tp3-iq8r-bf16i8
arm=stock
rep=A1
root="$BC_WORK_ROOT/eng22/$(basename "$RELEASE")/$layout/stock-short2"
mkdir -p "$root"
export STATE="$root/state-$arm" OUT="$root/$rep"
# Start when GPU is free to avoid holding the build lease behind a card job.
agent-lease acquire build --exclusive --wait --ttl 30m --est 10m --purpose "ENG22 quiet $layout $arm $rep" -- \
  agent-lease acquire gpu --wait --ttl 20m --est 10m --purpose "ENG22 $layout $arm $rep" -- \
  bash tools/lab/radiance/eng22-arm.sh "$layout" "$arm"
```

For a card-free preview use a fresh OUT and run
`bash tools/lab/radiance/eng22-arm.sh "$layout" "$arm" --render-only`.
Each comparison uses a separate directory named for the pair.

| Production layout | Stock against | Change |
|---|---|---|
| glimmer15-tp3-iq8r-bf16i8 | short2 | Seven drafts alone, three from two decoding sequences |
| flashnext-4gpu | load | Ceiling four, adaptive depth with load control and traversal verification |
| qwen27b-tp3-long-q8 | window | Adaptive window over the existing 7/3 switch |
| qwen4-tp2-xtx-iq8r | window | Adaptive window at ceiling three |

Start with stock. Use repeated rounds and per-position counters to estimate
the yield lost by truncation and the step time needed to beat control spread.
Use measured row costs as described in ENG22. The Flash-Next stock ceiling
cannot reveal fourth-position acceptance. Use the earlier fixed-four evidence
for that comparison. Run B only on a projected gain, then B A only on a signal.
The Flash-Next comparison changes both depth and ceiling, so a gain cannot
be attributed to load control alone.

## Interpret the evidence

The references below are to upstream v2.13.0. Check the actual log names on
the build under test. A successful launch alone proves no controller acted.

- In core/config.cpp:2155-2198 block and adaptive depth enable coupling.
  Adaptive depth excludes block verification and adaptive window. The
  traversal control explicitly enables coupling. In core/sample/sampler.cpp:936-960
  the block rule requires sampled linear head proposals with matching state.
  Greedy, tree and lookup rows cannot prove a block gain.
- Flash-Next serial MTP can stop rounds. In core/engine_draft.cpp:744-877
  load control selects rounds from five active sequences by default.
  Check the eight-session log for load decisions and the final depth shares,
  rounds/step, lawless rows and wait costs (lines 574-598). At four sessions
  the default load threshold should leave the depth rule alone.
- Glimmer, Qwen4 and 27B use DFlash2. The cut at core/engine_draft.cpp:1318-1358
  truncates verification after drafting. It skips readback for greedy-only
  batches and keeps full width unless lawless depth is specified. Serial load
  selection does not run here. Record confidence cuts separately from window
  counters. Without a runtime cut trace mark activation unproven.
- Adaptive window applies to both kinds (core/sched/scheduler.cpp:490).
  Compare per-round draft_metrics.verify_depth_counts and hybrid head/lookup
  deltas. Use the share below the active ceiling outside final partial steps.
  Stock may omit the counter. Only full widths give no evidence of shortening.
  Positions reached can fall through rejection alone.
- Compare rounds.jsonl by clients (4 first, then 1 and 8), kind, temperature
  and seed. Report wall tokens/s, decode_ms_per_step, accepted_per_generation_step,
  and emitted tokens. Compare greedy text hashes per stream against repeated
  controls. Investigate a difference before promotion. Coupled sampling changes
  seeded draws and requires a distribution check. Require improvement beyond
  control repeat range and no loss at any load. Keep existing settings if
  inconclusive. No configuration in this screen ships automatically.
