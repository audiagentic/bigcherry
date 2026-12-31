# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Current release

The current published bundle is [2140.7.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.7.2) (31 December 2026 in Australia), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified. See the [retained release evidence](../../../../../evidence/2026-11-24-gate-e-runs/README.md) for earlier client throughput and separate engine step counters.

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
