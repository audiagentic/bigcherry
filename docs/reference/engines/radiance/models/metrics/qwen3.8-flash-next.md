# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Current release

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). [Gate E](../../../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 149.9 | 3911 | 136.4 | 203.0 | 25.4 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. See the evidence for easy-prompt throughput, engine step counters, mixed-load TTFT and repeatability. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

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
