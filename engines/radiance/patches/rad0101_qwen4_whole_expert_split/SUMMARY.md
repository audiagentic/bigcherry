# rad0101_qwen4_whole_expert_split

**Status:** untested
**Plan item:** none

## Summary

An explicit native `--expert-split` list opts the Qwen4 architecture into disjoint whole routed experts. Without the list, the native width-sharded layout remains unchanged. Reuses the native expert-split validator, replicated router, local scatter and gather, and existing rad0002 remote-MoE path for normal IQ8R TP2.

## Outcome

Card-free recording graph, engine layer-map and placement contracts, and CPU numerical references pass. Experimental only; no GPU performance or correctness qualification. TP3 DFlash2 geometry, IQR helper support, and EP shadow/mask-only modes remain unqualified. The latter modes are explicitly refused. No production source membership.

## Detail

Select experiment `qwen4-whole-expert` over source `radiance`. The programme and test harness are in `tools/lab/radiance/qwen4-multigpu`. The planning item is pending authoritative allocation; do not reuse the occupied RUM41 ID. The native CLI setting still needs a managed serving-contract binding before deployment.
