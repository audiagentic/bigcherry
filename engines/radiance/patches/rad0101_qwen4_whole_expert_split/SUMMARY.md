# rad0101_qwen4_whole_expert_split

**Status:** validated
**Plan item:** none

## Summary

An explicit native `--expert-split` list opts the Qwen4 architecture into disjoint whole routed experts. Without the list, the native width-sharded layout remains unchanged. Reuses the native expert-split validator, replicated router, local scatter and gather, and existing rad0002 remote-MoE path for normal IQ8R TP2.

## Outcome

Radiance 2.6.0 composition: 44/44 patches clean; recording builder with real engine remote-map logic: 6 cases, 23514 checks passed. Managed serving contract and plan-cache key regressions pass. Experimental only; integrated GPU correctness and performance not qualified. TP3 DFlash2 geometry, IQR helper support, and EP shadow/mask-only modes remain unqualified. The latter modes are explicitly refused. No production source membership.

## Detail

Composed in the managed `radiance` source; the model config opts in with `expert-split`. Run `tools/lab/radiance/qwen4-multigpu/check_whole_expert.py --source COMPOSED --scratch SCRATCH` against the selected composed source. The typed expert_split binding separates width-sharded and whole-expert plan keys. Native prequeued helper integration and GPU qualification remain separate; no shipped profile selects the experiment.
