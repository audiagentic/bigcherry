# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Current release

Published bundle [2130.6.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.6.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `90b9e75e`) on its second run: the first failed when NemoChonk hung on its first request, seen once in 13 starts, deferred until it recurs ([RSC65](../../../../../../docs/planning/completed/run-serving-configuration/RSC65.md)). The [2130.1.0 measurements](../../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 170.8 | 3870 | 140.9 | 257.5 | 32.2 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| flashnext-4gpu | 162.6 | 349.0 | 2.10 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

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
