# DBlaze proposal and verification widths

Use the [private Hy4.1 build](../README.md) and the
[ordered Engram and paired head plugin](../xtx/README.md). Keep one
active drafting lane, hybrid lookup off and a private DBlaze V3 model.
The experiment does not change the release engine, kernels or layouts.

## Fixed controls

Set `num-speculative-tokens` to each integer from 1 to 7 in the model
entry. Leave `draft-window` fixed and omit `verify_row_pct` from the runtime settings.
For DFly2.1 at depth one, stage the anchor and one masked row to meet
the engine's minimum query size. The causal anchor cannot see that
second row. Only position zero goes through the draft output head and
only its one token can reach target verification. Check that the engine
reports one proposal over two rows. Depth two is the control for the
paired vocabulary kernel.

## Adaptive trials

Start with these model settings for the native adaptive verification
control. A block head computes its full proposal. Radiance updates each
position's conditional acceptance estimate on completed steps, then
limits how many proposed tokens the next target step verifies.

```yaml
num-speculative-tokens: 7
draft-max-lanes: 1
draft-hybrid: 'off'
draft-window: adaptive
```

To try the alternative policy add a top-level integer
`"verify_row_pct": 12` to the private runtime's `experts.json`. Choose
a whole percentage from 1 through 100. It estimates the cost of one
more verification row relative to a depth-one step. The lab launcher
passes the validated setting to the engine as `HY41_VERIFY_ROW_PCT`.
Check for the selected price in the engine log on every start. A shell
variable alone did not reach the serving child. Omit the field for
native pricing. The custom policy requires an adaptive window with
depth zero disabled and no separate head-depth override.

For prefix length *d*, expected output is one target token plus the
sum of the survival probabilities of the first *d* draft positions.
Survival at *j* is the product of conditional acceptances through *j*.
Divide expected output by the relative step cost
`1 + (d - 1) × price / 100`. Once an extra position fails to improve
that ratio, no later position can recover it at the same marginal cost.
The estimate has a five-observation half-life and waits three verifies
between window changes. Radiance retains its own prior, per-sequence
counters, treatment of unreached positions and concurrency gate.

Add `draft-short-from: 2` to make a short pass available. For a causal
DFly2.1 chain with only one drafting lane, the lab engine also chooses
this pass when the scheduler's planned prefix fits in two rows.
This skips later draft work and allows the paired head to run. Longer
prefixes use the full proposal block. Check the engine's `HY01 block
active` lines to confirm which passes actually ran. Above one decoding
sequence the load gate normally suppresses drafting, including the short
pass. A group can still draft at the tail.

Only the width changes. The target still scores each verified token.
Changing batch shapes can change floating-point rounding and greedy
text. Keep short-answer and retrieval checks separate from throughput.
This policy uses past outcomes. It does not consume the model's learned
confidence weights.

## Measurement

Run the parent protocol with three trials at each concurrency, then
`draft_workload.py` on the same start. Use unique prompts, with single
writer trials 10–12 for `free_clients.py` and 0–2 for the other groups.
Keep a before and after `/stats` snapshot per trial. Allow counters to
settle outside the timed interval. For the adaptive histograms, sample
`/metrics` alongside each snapshot and subtract the before count from
the after count for each depth of `radiance:draft_verify_depth_total`.
This measures the number of tokens selected for verification. A short
proposal can still have fewer tokens verified than it proposed.

```sh
python3 "$lab/draft_positions.py" "$results" "$depth"
python3 "$lab/draft_report.py" --workloads "$results"
c++ -std=c++17 -O2 "$lab/verify/price_test.cpp" -o "$out/price-test"
"$out/price-test"
c++ -std=c++20 -I"$out/src/core" -I"$out/src/abi" -I"$out/src" \
  -I"$out/src/core/sched" "$lab/verify/controller_test.cpp" \
  "$out/engine/core/librad_core.a" -lpthread -ldl -o "$out/controller-test"
HY41_VERIFY_ROW_PCT=12 "$out/controller-test"
```

The controller test first expects two configuration errors. It checks
that repeated misses shrink the window, successful predictions grow it
again and simultaneous requests retain separate histories.

Use the configured maximum as the report depth. Conditional acceptance
divides by the proposals that reached a position. Prefix yield divides
by all verifies that reached the first position. Blank rates have no
denominator. Compare the sum of position hits with the response usage
counters, especially at short group tails. The difference is recorded
once per task and repeated on each position row. Never assign an
unobserved hit to an individual position.

See the [experiment and per-trial evidence](../../../../docs/evidence/2027-01-02-eng39-splits/adaptive/README.md).
