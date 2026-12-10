# rad0101_qwen4_whole_expert_split promotion evidence

Model: Qwen4-35B-A3B IQ8R whole-helper (expert-split 128,128, two gfx1100 ranks TP2 exact, one gfx1201 head helper, p2p off), lane build of main with rad0101 and rad0102 composed.
Mechanics: patch-rebase-check --all 45 clean on Radiance 2.8.0; patch-package tests pass; the plan-time expert-split check (#2595) refuses a bad split before the engine loads; the whole-helper layout starts (docs/evidence/2026-12-10-rum47-defer-layer-map-wait).
Activation: the option is the model's expert-split in the native config (typed serving binding and plan-cache separation); without it the width-sharded path runs unchanged.
Identity: greedy token IDs of the whole-expert split arm equal the width-sharded helper arm on the same build (three prompts of 64 tokens, 64 of 64 each, docs/evidence/2026-12-10-rum47-defer-layer-map-wait), and the split arm's IDs are identical with the native prequeue off and auto, sequentially and in repeated concurrent batches, and after six cancellation rounds under load (docs/evidence/2026-12-10-rum47-native-prequeue).
A/B: the split arm with prequeue auto 245.1 tok/s against 158.7 with off on a single 256-token request (not a benchmark); the managed DFlash2 rate is not measured. Not qualified: a model other than Qwen4, live placement moves, a second helper.
