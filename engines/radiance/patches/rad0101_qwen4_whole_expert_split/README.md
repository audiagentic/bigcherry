# rad0101_qwen4_whole_expert_split

**Status:** untested
**Plan item:** none

## Summary

An explicit native `--expert-split` list opts the Qwen4 architecture into disjoint whole routed experts. Without the list, the native width-sharded layout remains unchanged. Reuses the native expert-split validator, replicated router, local scatter and gather, and existing rad0002 remote-MoE path for normal IQ8R TP2.

## Outcome

Radiance 2.6.0 composition: 44/44 patches clean; recording builder with real engine remote-map logic: 6 cases, 23514 checks passed. Managed serving contract and plan-cache key regressions pass. Experimental only; integrated GPU correctness and performance not qualified. TP3 DFlash2 geometry, IQR helper support, and EP shadow/mask-only modes remain unqualified. The latter modes are explicitly refused. No production source membership.

## Detail

Composed in the managed `radiance` source; the model config opts in with `expert-split`. Run `tools/lab/radiance/qwen4-multigpu/check_whole_expert.py --source COMPOSED --scratch SCRATCH` against the selected composed source. The typed expert_split binding separates width-sharded and whole-expert plan keys. Native prequeued helper integration and GPU qualification remain separate; no shipped profile selects the experiment.

### Promotion record

Tier: profile-evidence

Model: Qwen4-35B-A3B IQ8R whole-helper (expert-split 128,128, two gfx1100 ranks TP2 exact, one gfx1201 head helper, p2p off), lane build of main with rad0101 and rad0102 composed.
Mechanics: patch-rebase-check --all 45 clean on Radiance 2.8.0; patch-package tests pass; the plan-time expert-split check (#2595) refuses a bad split before the engine loads; the whole-helper layout starts (docs/evidence/2026-12-10-rum47-defer-layer-map-wait).
Activation: the option is the model's expert-split in the native config (typed serving binding and plan-cache separation); without it the width-sharded path runs unchanged.
Identity: greedy token IDs of the whole-expert split arm equal the width-sharded helper arm on the same build (three prompts of 64 tokens, 64 of 64 each, docs/evidence/2026-12-10-rum47-defer-layer-map-wait), and the split arm's IDs are identical with the native prequeue off and auto, sequentially and in repeated concurrent batches, and after six cancellation rounds under load (docs/evidence/2026-12-10-rum47-native-prequeue).
A/B: the split arm with prequeue auto 245.1 tok/s against 158.7 with off on a single 256-token request (not a benchmark); the managed DFlash2 rate is not measured. Not qualified: a model other than Qwen4, live placement moves, a second helper.
