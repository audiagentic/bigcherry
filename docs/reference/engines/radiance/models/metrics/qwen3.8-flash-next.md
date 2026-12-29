# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Current release

Published bundle [2140.0.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.0.0), 29 December 2026; upstream Radiance 2.14.0 (`9de96b5faed138c869a36611e8f269d229454c4c`). The [release measurements](../../../../../evidence/2026-11-24-gate-e-runs/README.md) record Gate E passing on five production presets at layout revision `828949657`. Layouts are separate from the runtime; later layout changes are not covered.

These figures were measured with the earlier cache setting (a fixed 524,288 tokens). The production layout now lets the cache take what the experts leave; its figures are still to be measured.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| flashnext-4gpu | 191.6 | 3297 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 141.1 | 391.6 | 162.3 | 413.0 | 2.21 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

Realistic one-request mean first-token time: 0.10 s. The [release record](../../../../../evidence/2026-11-24-gate-e-runs/README.md) separates engine step counters from client throughput.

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

## Radiance 2.14.0 candidate

The [stock-power comparison](../../../../../evidence/2026-12-29-rum79-radiance-2140/window.md) measured 19.38 and 63.09 ms per decode step on easy prompts at one and eight clients. Real prompts took 18.88 and 42.77 ms per step. The cold long prompt reached its first response in 2.052 s. Gate E will replace these candidate figures after release.
