# rad0128_glm10_pipelined_prefill

**Status:** untested
**Plan item:** GLM10

## Summary

Adds the full two-piece Muse Glimmer prefill schedule, including the embedding, attention and FFN collectives.
Preserves per-group KV coordinates, combined mixed attention launches and the serial block-boundary arithmetic.

## Outcome

Opt-in glm10-pipelined-prefill experiment only. Card runs so far give identical output in fixed-mix controls
(see docs/evidence/2026-12-22-glm10-pipelined-prefill); promotion is not requested. Packed KV retains the local
GQA16 gate and uneven TP3 requires int8 KV.
