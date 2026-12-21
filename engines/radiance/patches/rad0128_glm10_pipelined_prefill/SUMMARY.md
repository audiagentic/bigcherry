# rad0128_glm10_pipelined_prefill

Status: untested. Plan item: GLM10.

Adds the full two-piece Muse Glimmer prefill schedule, including embedding,
attention and FFN collectives. Preserves per-group KV coordinates, combined
mixed attention launches and the serial block-boundary arithmetic.

Registered as an opt-in experiment pending compilation and card
qualification. Companion component changes add packed H128/GQA8 readers
for uneven TP3. Numerical equivalence and throughput remain unverified.
