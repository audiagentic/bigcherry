# Radiance performance comparisons

Use the [Radiance benchmark table](README.md#radiance-v241-benchmarks)
for results on the current upstream pin. Read the linked model page
before comparing numbers: engine prefill, decode step latency and
client output throughput are different metrics.

For a fair comparison, match the model and quantisation, GPU layout,
power and placement policy, prompt and cache state, and request
concurrency. A comparison between BigCherry builds does not establish
a speedup over unmodified upstream Radiance.

Keep older measurements in the [Radiance archive](../../../../docs/archive/radiance/PARITY-v1.14.0.md).
