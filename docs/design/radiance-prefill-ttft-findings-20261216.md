# Flash-Next cold 27K prefill: where the time goes (card-free analysis, 2026-12-16)

Status: findings for slice 4 (prefill TTFT) of the consolidated Radiance plan. Source reads and the existing trace,
stamp and counter captures of the 2090.25.0 stored plan (R9700 engine, two 7900 XTX head helpers, one 6900 XT tail
helper, 2048-row chunks). Nothing here was run on a card for this document; every number is from those captures.

## What the cold 27K TTFT is

- TTFT 9.2 s is engine step time: step counters give 0.69 to 0.71 s per 2048-row step, 17 prefill steps, 9.9 s of step
  time over a 10.2 s window. There is no host gap outside the steps.
- Per layer-chunk that is ~14.4 ms: the trunk before the publish (~5 ms), the publish-to-add window, the add and the
  write behind it.
- The window (publish to add) is **helper-bound**: with the add op spinning on the engine card, the engine does ~1.4 ms
  of local work (local experts, shared expert, scatter) and then idles until the slowest helper's rows arrive. The 6900 XT
  tail is the slowest in 81% of calls (462 of 572). Window p50 ~9.3 ms = tail helper_gpu 8.4 + publish 0.65 + return 0.3.
- The 7.1 ms "local window" quoted earlier was an all-calls average over small steps as well; small steps are
  helper-floor-bound (about 2.3 ms a layer of weight reads), 2048-row steps are tail-bound.

## The tail helper's 8.4 ms at 2048 rows (median per call)

| part | tail (6900 XT) | XTX helper 0 | XTX helper 1 | note |
|---|---|---|---|---|
| routes in the call | 1,932 (p90 4,218) | 8,759 | 8,442 | tail has ~10% of the 20,480 routes |
| activation in (act) | 0.98 ms | 0.44 | 0.64 | ~3.4 MB of the rows with a route, ~3.5 GB/s |
| expert GEMMs (gemm) | 5.55 ms (p90 10.2) | 2.64 | 2.48 | tail fit: 1.91 us a route + 1.70 ms fixed; XTX 0.24 us + 0.56 ms |
| result write (write) | 1.77 ms | 0.76 | 0.76 | ~6.8 MB of the rows with a route, ~3.9 GB/s |
| helper total | **8.37 ms** (p90 14.2) | 3.83 | 3.88 | |

Reading it:

- GEMM is 66% of the tail's call. Its marginal cost per route is 8x the XTX's, ~5 TFLOP/s achieved against ~46 TFLOPs of
  `v_dot2` peak; the fixed 1.7 ms is weight reads and latency over ~100 active experts at 1 to 5 rows each (~165 GB/s).
- Act plus write is 2.75 ms (33%) and is link-bound, not kernel-bound. Both skip rows with no route already (see below);
  the tail's measured 3.5 to 3.9 GB/s equals a PCIe Gen3 x4 path (the engine's own probe lists the chipset hop as 8 GT/s
  x4), against 12 to 14 GB/s on the XTXs.
- The seed heat file predicts the tail owns ~1.2% of the route mass; the benchmark's random-word prompt routes ~10%.
  Tail kernel work must be judged on measured routes, not on the seed.

## Closed candidates (do not reopen without a measured gain)

- **Chunk size.** 4096 gives the same TTFT as 2048 (9.3 against 9.4 s); 8192 cannot start (helper 2 at 14.13 of
  14.53 GiB).
- **hc_read/hc_write retune.** hc_write is at 83% of its bandwidth bound; hc_read's bound is compute (the two low-rank
  products, ~27 GFLOP a call), ~140 us at peak and ~250 to 300 us realistic against ~395 us measured, with a purpose-built
  prefill form (PF2/PF3) already in the library. Ceiling ~0.2 to 0.6 s of 9.2.
- **Layer pipeline across cards.** Not worth it: it needs pipeline parallelism the engine does not have, a gfx1100 trunk,
  and the stage-2 card is also a helper. Estimated 18 to 30% at best for a large change.
- **Chunk pipelining already in the engine.** The pipelined-prefill patch family overlaps an all-reduce inside one step of
  the dense model; it does not apply to Flash-Next.
- **Skipping rows with no route (act in, write out).** Already done and on by default: the helper's sparse activation copy
  (`sparse_act`) copies only rows a route names, and the result write skips tokens with no route; the engine's add reads a
  helper's row only for tokens it routed there. About 35% of rows have no tail route, and the measured act and write times
  are for the reduced rows. RAD41's lossy format candidates (fp8, int8 per row) are a different, KLD-gated trade and stay
  unopened.
- **Tail kernel by dot4.** A `v_dot4_i32_i8` variant is not bit-identical (the weight lookup values exceed int8 and the
  activations are E4M3); it is a numerics change, not a drop-in.

## Open levers for slice 4, in order

1. **Stager copy slack (card-light, read-only).** The engine pools 4.65 GiB of its own experts in host memory and copies
   them to the card ahead of each prefill step above 1024 rows. That is ~7.2 GB/s over a step of 0.69 s, close to a Gen4
   x4 link's practical rate. Whether the copies are on the critical path decides every placement move that grows the pool
   (see 2). Measure: poll the engine's `/stats` route: `experts.staged_bytes`, `experts.stage_copies`,
   `experts.staged_units`, `experts.stage_overflow` and `link.h2d_bytes` give copied bytes and copies per step; with the
   step counters from `/metrics` (`engine_steps_prefill_total`, `engine_step_seconds_total`) that is bytes per step and
   GB/s. A separate host-to-device bandwidth measure of the same card gives the ceiling.
2. **Tail share down, engine pool up.** Setting a smaller tail `budget-mib`, or growing the engine's expert plane, moves
   the tail's coldest units to the engine pool, where the engine's own GEMM computes them. By measured cost per unit the
   engine is the cheapest place (~0.2 ms per 1% of units against ~0.3 for an XTX and ~0.35 for the tail); the window
   would fall from ~9.3 towards ~6 ms. It is capped by (1) and it touches decode (experts the decode steps read over the
   link), so it needs the decode A/B and the stored-plan gate.
3. **Tail GEMM tile (bit-identical).** Output-lane row batch 8 to 16, decode hoisting into LDS, occupancy. Acts on the
   ~3.7 ms marginal part; worth ~1.2 to 1.8 ms on the tail, ~4 to 9% of TTFT. Needs a tail-owned capture (the replay set
   holds head-helper captures, whose distribution is hot-expert-heavy: median 5 rows an expert, 94% of routes in experts
   above 32 rows) and the bit-identity hashes on three captures. Does not touch decode if gated above ~64 rows.
4. **Tail removed.** The shipped two-XTX layout without the tail is the upper bound on what a faster tail can give; its
   cold 27K TTFT bounds items 2 and 3 (measured, below).
5. **Time outside steps with a large engine pool.** See the canary below; it is a lever of its own and grows with the
   pool that item 2 would enlarge.

## Canary: the same prompt without the tail helper

Shipped two-XTX layout (no tail), same cold 27K fill twice, step counters polled at 10 Hz:

| | four-card (tail) | two-XTX (no tail) |
|---|---|---|
| cold 27K TTFT | 9.25 / 9.11 s | 8.04 / 7.93 s (-13%) |
| median 2048-row step | 0.689 s | 0.497 s (-28%) |
| step seconds over the fill | 9.3 s (TTFT 9.1 s) | 5.80 s (TTFT 7.9 s) |
| time outside steps | ~0 | **~2.1 s** |
| engine pool in host memory | 4.65 GiB a rank | 16.31 GiB a rank |

- The tail costs ~0.19 s a chunk (~4 ms a layer-chunk), as the helper trace said: even with the pool-fed XTXs the
  no-tail window is shorter. A faster tail therefore has up to ~13% of TTFT on offer, and the engine pool taking its share
  is what the two-XTX layout already does.
- The gain is cut by ~2.1 s that appears outside the engine's step time when the engine pool is large.

## Open item: time outside steps with a large pool (not yet explained)

What step time measures: the scheduler's step clock runs from the start of the batch build to the end of the step after
the drafter (`step_start_` to `step_finished`); the host's planning, admission and commit between steps are outside it
by definition, and so is everything before the first step and after the last. Candidates for ~2.1 s that grow with the
pool, from source, none yet measured:

1. **Loan reclaim and refill at admission.** The engine lends the part of the KV cache carve nothing holds to the expert
   slab (6,909 slots, 16.31 GiB here against 1,970 slots, 4.65 GiB on four cards); "filled as it lends them". A request's
   KV demand takes the loan back (`reclaim`: a host wait that drops the units to their host copies and drains both
   streams), and refilling lent slots is a copy of the pooled experts over the engine card's link. 16.3 GiB at the
   ~7 GB/s that link sustains is ~2.3 s, the size of the gap; 4.65 GiB would be ~0.7 s.
2. **Link contention with the stager.** Refill copies compete with the prefill stager's ring copies on the same link; that
   would stretch steps (inside the clock), not add outside time, but it matters for the slack measurement.
3. **Between-step host work** (planning, commit, prefix-checkpoint writes every 4096 tokens: 72 slots of 112 MiB in
   pinned host memory), independent of the pool but possibly slower when the link is busy.
4. **Before the first step:** tokenising and templating 27K words, prefix-cache lookup. Identical in both layouts, so it
   cannot explain the difference.

Measurements that separate them without a new build: poll the engine's `/stats` beside `/metrics`: `experts.flex_bytes`
and `experts.flex_capacity` (loan in use and offered), `link.h2d_bytes`, `link.prefetch_bytes`, `link.staged_bytes`,
`experts.staged_bytes`, `experts.stage_copies`, `experts.stage_overflow`. Refill shows as `h2d_bytes` and `flex_bytes`
rising outside the stager's `staged_bytes`; for per-step gaps run one arm with the engine's `--diagnose` mode, whose step
ring records each step's duration and end time (gap = next end - next duration - this end). Compare both layouts back to
back in one lease.
