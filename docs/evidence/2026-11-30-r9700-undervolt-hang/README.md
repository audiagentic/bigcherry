# R9700 undervolt hang under mixed serving load; efficient moves to -100 mV

Plan items RSC26 and REL01. 2026-11-30, one gpu lease per run. Model and config: `qwen27b-tp3-long-q8` (two gfx1100 ranks and
one gfx1201 rank, the R9700) with `max-model-len: 524288`; the lane build with rad0076 and rad0077 (diagnostics off) unless noted.
Load: one decode stream beside long prompts (about 110K to 135K tokens) one after another. Each step changed one thing.

## What failed

The failure is always the same: the R9700 queue stops on `r4d_attn_prefill_kernel` while both XTX ranks wait in the
all-reduce; the engine reports no queue advance and exits (code 70); once a queue fault on the same kernel instead. It first
looked like a RAM-offload (host KV tier) problem, but it is not: it reproduces with the tier off.

| Run | Host KV tier | Power | Result |
|---|---|---|---|
| earlier and first approved round (3 runs) | on | efficient | hang or fault each time |
| kernel-argument shadow diagnostic on | on | efficient | clean (1 run) |
| chained-launch acquire on | on | efficient | hang |
| control | off | efficient | hang after about 4.5 min |
| control | off | stock (lane build) | clean |
| control | off | stock (release 2031.1.1) | clean |
| control | off | XTX efficient, R9700 stock | clean |
| R9700 -75 mV (XTX efficient, R9700 -300 MHz, 210 W) | off | sweep | clean (2 runs) |
| R9700 -100 mV (same) | off | sweep | clean (1 run) |

The efficient R9700 setting before this change was -300 MHz, -125 mV, 210 W. Its qualification (2026-11-27) was kernel and
memory pressure tests, not the model under mixed load; a third party had reported an R9700 hang at -100 mV.

## Quick stress test

A ten-minute serving stress (one decode stream beside back-to-back distinct ~130K-token prefills from the first second, no
warm-up, stop at the first stall) separates the two: efficient (-125 mV) stalled after 345 s (4 prefills); stock survived
600 s (8 prefills). At -100 mV (XTX efficient, R9700 -300 MHz and 210 W) two runs each survived 600 s (8 prefills).

## Decision

Owner, 2026-11-30: use -100 mV on the R9700 (other settings unchanged), after quick sanity checks. Watts were not measured in
these runs; earlier measurements put the stock R9700 at about 216 W decode and 218 W prefill, so the 210 W cap (the driver's
minimum) saves only a few watts, and the voltage offset mostly buys clock within the cap rather than lower power.

## Not shown

The cause is an undervolt that is unstable on this card under this load; that is inferred from the controls, not observed
directly (no kernel log is readable in the container). One clean run of the diagnostic arm suggests that launch timing changes
the odds. RAM offload's own checks (restore verification) are separate (RSC26).
