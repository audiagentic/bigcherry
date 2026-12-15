# Flash-Next: the tail helper's share sets prefill time, and a smaller share helps decode too

Release 2090.25.0, `flashnext-4gpu` (engine on the R9700, two XTX head helpers, the RX 6900 XT as the tail helper), speculative depth 3,
stored plan per arm. Each arm is a fresh start with a fresh plan, two cold 27K prompts (2048-row chunks), then decode at 1 stream
(900/256, seed 7) and 8 streams (900/128, seed 11), two repetitions each. The only difference between arms is the tail group's
`budget-mib` (an existing helper-group field); units the tail no longer owns go to the engine's host pool.

## Result

| Tail share (owned experts, GiB) | Cold 27K TTFT (s) | Decode step, 1 stream (ms) | 8 streams (tok/s) |
|---|---|---|---|
| 100% (4,941, 11.66) | 9.25, 9.11 | 24.0 | 214-218 |
| 75% (3,704, 8.74) | 8.38, 8.61 | 23.55 | 221 |
| 50% (2,470, 5.83) | 7.67, 7.64 | 23.26 | 228 |
| 25% (1,235, 2.92) | 7.17, 7.10 | 23.19 | 242 |
| 10% (494, 1.17) | 7.10, 7.04 | 22.98 | 240 |
| no tail (`flashnext-2xtx`) | 8.04, 7.93 | not compared | not compared |

TTFT falls 23% and the 1-stream decode step 3.4%; 8-stream throughput rises 11%. The gain levels off at about a quarter of today's
share. Single-stream tokens per second is not comparable across arms (draft acceptance moved with each plan: 2.70-3.41 tokens per
step), so the decode comparison is ms per step.

## Why

- Prefill is the engine's trunk work (about 5 ms per layer and 2048-row chunk) followed by a window of about 9.3 ms that ends when the
  slowest helper's rows arrive. The step counters give 0.69 s per chunk, 14.4 ms per layer, and step time equals TTFT in steady state.
- In 572 matched 2048-row calls the tail helper was the slowest in 81%: helper time 8.4 ms (p90 14.2) against 3.84 and 3.88 ms for the
  XTX helpers. It holds about 10% of the routes but takes 2.2 times as long. Fits over the calls: tail 1.70 ms + 1.91 us per route;
  XTX 0.56 ms + 0.24 us per route. About a third of the tail's time is activation in and result out over a Gen3 x4 host link
  (about 3.5 and 3.9 GB/s); the rest is the W4 grouped GEMM running at about 11% of its dot-product peak.
- In decode the same card is the slowest helper in 73% of layers (4 routes at about 115 us, a fixed-cost floor).

## What did not move prefill

- Chunk size: 4096 tokens gave 9.3 s against 9.4 s at 2048 (the step doubles); 8192 does not start (the tail card is full).
- Adaptive draft depth (`draft-depth adaptive`, stop 0.6, 0.4, 0.2, five speculative tokens): the same as depth 3 in every arm
  (105.1 tok/s, 2.94 tokens per step; 8 streams 214-217). Fixed depth 5 gives +15% at one stream and -10% at eight.
- Hyper-connection read/write at the prefill shape: write at about 83% of memory bandwidth, read bound by arithmetic at about 35% of
  the matrix peak; a retune is worth at most 0.2-0.6 s.
- Host link: stager copies per cold fill are 1.7 GB (4-GPU) and 3.5 GB (no tail), 0.2-0.4 GB/s against about 7 GB/s; the loan of idle
  KV space is not recalled or refilled during a fill. In the no-tail layout about 2 s of TTFT is outside engine steps; it is not
  present in the four-card layout and is open.
- Dispatch stamps do not cover prefill chunks: a pass the prefill stager arms for is issued live and is not timed.

## Method notes

The helper lane trace gives per-call helper time, routes and the engine's publish-to-add window. The engine's step counters polled at
10 Hz give per-step seconds and tokens; `/stats` gives the staged bytes and loan fields. A profile-ops run is serialised and only
usable for ratios of compute ops.
