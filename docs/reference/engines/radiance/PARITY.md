# Radiance performance comparisons

Start with [release validation](README.md#release-validation). For technical
background see the [v2.4.1 candidate measurements](../../../evidence/2026-11-30-rel02-2.4.1-regression/README.md).
Prompt processing rate, decode step latency and client output throughput
are different metrics.

For a fair comparison, match the model and quantisation, GPU layout,
power and placement policy, prompt and cache state, and request
concurrency. A comparison between BigCherry builds does not establish
a speedup over unmodified upstream Radiance.

Keep older measurements in the [Radiance archive](../../../../docs/archive/radiance/PARITY-v1.14.0.md).
