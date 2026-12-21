# rad0128_glm10_pipelined_prefill

Status: untested. Plan item: GLM10.

Adds the full two-piece Muse Glimmer prefill schedule, including embedding,
attention and FFN collectives. Preserves per-group KV coordinates, combined
mixed attention launches and the serial block-boundary arithmetic.

Registered as an opt-in experiment pending card qualification. Packed KV
retains the local GQA16 gate; uneven TP3 requires int8 KV. Packed GQA8
readers are outside this patch. Numerical equivalence and throughput remain unverified.
