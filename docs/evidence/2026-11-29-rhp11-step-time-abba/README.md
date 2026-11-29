# RHP11: step time while experts are being swapped (A B B A), flashnext-4gpu

29 November 2026. The build, config (stock power) and load of
[the forced-move stress](../2026-11-29-rhp11-forced-move-stress/README.md): the lane build of #1855, 6 streams x 12
repeats x 1,024 tokens (MTP draft 3) beside ten 44K document prefills. Four arms in the order A1 B1 B2 A2, one start
and one gpu lease each.

- **B (swaps):** `rhp20/tail.experiment.json`, 1,002 swaps.
- **A (control):** the same lab-profile `forced_churn` plan with one `auto_swap` step, `repeat` 1 and `pace_requests`
  4294967295. The helper proposes only after that many completed lane requests, so no swap is ever issued: the same
  code path and plan kind, without the swaps. Its stop check reports 0 of 1 and `serve` exits 97, as expected.

All four arms started from the same owner map, sent identical prompts and finished the load. A1 and A2 attempted no
swap; B1 and B2 committed 1002 of 1002 with none aborted or in flight. In both B arms the last swap had resolved 244 s
after the load started, so repeat 1 (which holds all the prefills) and repeats 2 to 4 ran wholly while swaps were
landing, at about 4 swaps a second. Repeats 5 to 12 had no swaps in any arm and show the difference between arms
that is not due to swapping.

## Result: the gate fails while swaps are landing

RHP06's limit during migration: median step time at most 2% worse, p95 at most 5%. Each figure is the median over the
repeats of both arms (`summary.json` has every repeat and each mirrored pair).

| Repeats | Figure | No swaps | Swaps | Change (pairs A1/B1, A2/B2) |
|---|---|---|---|---|
| 2-4, swapping | decode event gap p50 | 50.44 ms | 52.15 ms | +3.4% (+3.3, +3.5) |
| 2-4, swapping | decode event gap p95 | 51.91 ms | 68.06 ms | **+31.1%** (+30.3, +31.9) |
| 2-4, swapping | decode event gap p99 | 52.92 ms | 71.53 ms | +35.2% (+35.1, +35.5) |
| 2-4, swapping | engine decode ms/step (round mean) | 48.48 | 49.40 | +1.9% (+1.8, +2.4) |
| 5-12, none in any arm | gap p50 / p95 | 50.47 / 51.72 ms | 50.57 / 51.87 ms | +0.2% / +0.3% |
| 5-12, none in any arm | engine decode ms/step | 47.84 | 48.76 | +1.9% (+2.3, +1.6) |
| 1, prefills and decode | gap p50 / p95 | 537 / 624 ms | 547 / 627 ms | +1.8% / +0.5% |

The event-gap changes appear only while swaps land. The engine's ms/step is 1.9% higher in the B arms both during and
after the swaps, so that difference cannot be put down to the swaps themselves (the cause was not examined).

Prefill first-token time over the ten prompts: 2.7% longer with swaps for the median prompt (1.1% to 3.5%).

## Disposition

The gate is recorded as failed and RHP11 stays open; the limits are unchanged. Open question: whether they hold at the
move rate the live policy actually produces, which is far below this forced rate. That is untested, not a pass.

## Limits

- These are percentiles of the client's gaps between stream events within each repeat, and the engine's mean step time
  per repeat. They are not a per-step time distribution from the engine.
- The forced schedule moves experts far more often than the live policy does (2026-11-19: 14 placement transactions
  in one run). This measures migration under stress, not the cost of the policy.
- As in the stress run, every swap was in layer 0. One session, two pairs, no numerical arm.
