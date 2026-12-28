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

## ENG22 output checks

Use three separate managed starts under the same lease rules. Use arm indices
0 and 1 for two stock runs and 2 for the candidate. Add `spechub` before
`libref` to the explicit kernel list in both private Flash-Next layouts.
For Glimmer use the production kernel list. Keep this probe separate from the
timing workload. Run from the checkout with `PYTHONPATH=tools`. For example,
on each Glimmer start with the URL, arm index and new output directory set, run

```bash
python3 tools/lab/radiance/eng22_law.py greedy --url "$URL" --model glimmer --arm "$INDEX" --output "$OUT/trace.jsonl"
python3 tools/lab/radiance/eng22_law.py sample --url "$URL" --model glimmer --arm "$INDEX" --output "$OUT/pilot.jsonl"
```

Run the sampled probe alone for Flash-Next with `--model flashnext`. The
200-seed pilot can stop a trial. Require at least one bit of empirical entropy
at a majority of positions per prompt. After reviewing the pilot collect the
remaining independent seed window with `--start 200 --count 800` and a new file.
A raw completion asks for 24 tokens so that the first nine are away from the
length limit. Eight workers refill slots without waiting for a whole batch.
A stop before position nine pads the remainder with an end symbol.

Run `python3 tools/lab/radiance/eng22_compare.py greedy` with all three trace
files. Each of eight fixed prompts runs once at each load. Cyclic padding
fills partial batches and is excluded from analysis. Inspect both gaps at
the first unequal token and the median, 95th, 99th percentile and maximum
absolute difference of shared-token log probabilities. An alternative outside
the top five is unresolved. Compare with stock across loads and stock repeats.
Check the unspeculated row counts and proposal counts before interpreting.

Run the same command with `sample` and the three pilot files, then with
`sample --seeds 1000` and all six sample files. NumPy is required. Each
comparison shuffles entire replies within prompt 10,000 times. For each
prompt, the first eight cells are token positions 2 through 9 and the next
eight are adjacent pairs from 1–2 to 8–9. Each cell reports empirical total
variation (TV), its upper-tail permutation p-value and the Holm adjustment
across 64 cells. The first Holm cutoff at family level 0.05 corresponds to
the smallest grid distance strictly above the eighth largest null distance.
A critical TV above one means this test cannot resolve that cell. This is an
observed rejection threshold, not a guarantee of statistical power. Compare
the candidate's mean TV to the stock repeat permutation 95th percentile,
including the stock repeat itself as a calibration check. A nonsignificant
result alone cannot establish equality.

For the additional greedy reference, privately remove drafting-specific
settings and set the draft count to zero. Capture with `reference` in place
of `greedy` and arm index 0. Give the comparison `--reference FILE`. Compare
the reference top-two log probability margin at the shared prefix through
the first flip, where either absolute margin is below one. Report missing
alternatives. Average means equally across loads above one and pool positions
over those loads for each prompt's 95th percentile. Average prompts and stock
replicates equally. Also restrict to comparable positions shared by both arms
for each control. The paired bootstrap uses 10,000 prompt resamples.

For the second sample table use `--minimum 20` to merge outcomes observed
fewer than 20 times in the pooled sample of a cell. Before looking at the
candidate, use `--controls-only` with only the two stock arms. Power estimates
use 200 random splits of stock replies. For each cell shift 2%, 5% or 10%
of one arm into the second most common outcome with at least 20 observations,
or the most common if only one qualifies. Leave cells without a target unchanged.
Report the median cell's rejection frequency at the first Holm cutoff and
the fraction of splits exceeding the stock mean TV envelope when shifting
all eligible cells. These simulations hold the observed critical values
fixed. They measure sensitivity to the specified changes in histograms.

The Glimmer replication was defined after the first sample rejected the
sixth token of the first prompt. Capture `replicate` on stock (index 0)
and short (index 2). This mode uses 4,000 fresh seeds per arm, 20001–24000
and 28001–32000. Give both files to `eng22_compare.py replicate`. The two
outputs in order are raw TV of position six and absolute difference in the
combined share of token IDs 24 and 26. Use 100,000 label permutations and
flag either p-value below 0.01. Keep the replication separate from the
original test.

For the independent Flash-Next check use capture mode `flash` with
`--model flashnext --count 1000` and fresh starts in index order 0, 2, 1.
The seed ranges are 40001–44000, 48001–52000 and 44001–48000 in that order.
Run `eng22_compare.py flash` with the three new files only. The grouped
stock mean TV must have permutation p at least 0.01. Otherwise the
comparison stops without judging load. Compare 1,000 load replies to
2,000 pooled stock replies per prompt using 10,000 permutations. Reject
on any Holm rejection at 0.05 over all 128 cells, either mean TV p below
0.01 or p below 0.01 for the fourth prompt at position six using fixed
bins for IDs 279, 264, 13, 11 and all other outcomes.
