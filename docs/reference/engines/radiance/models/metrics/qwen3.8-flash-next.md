# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Current release

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `flashnext-4gpu` — FP8 trunk / IQ4R experts; R9700 (TP1), two RX 7900 XTX and RX 6900 XT remote expert helpers; int8 KV; 262,144 tokens × 8 configured sessions; draft width 3. The configured window and session limits are not actual workload lengths.

The gate explicitly treats this layout's speed readings as functional results because of the concurrent host load. No qualified current-release throughput or latency result is published here. A quiet-host repeat is required.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

## Earlier records


Older releases; these are not current-release results.

- [Tail helper share](../../../../../evidence/2026-12-16-flashnext-tail-share/README.md) (2090.25.0, `flashnext-4gpu`
  with the RX 6900 XT owning 100% down to 10% of its budget, and `flashnext-2xtx` without it): cold 27K time to first
  token, one-stream decode step and 8-stream throughput. It is the evidence for the 25% tail share seeded for
  `flashnext-4gpu`.
- [Where a decode step goes](../../../../../evidence/2026-12-15-flashnext-step-split/README.md) (2090.25.0,
  `flashnext-4gpu`): engine kernel time, helper hand-off waits and expert units on the engine card.
- [Live-policy calibration values](../../../../../evidence/2026-12-15-flashnext-calibration-values/README.md)
  (2090.19.3 and 2090.22.0): cold 27K time to first token.
