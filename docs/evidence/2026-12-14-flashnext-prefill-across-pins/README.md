# Flash-Next prefill across Radiance pins, and the serving settings around it (2026-12-14)

## Question

An earlier same-day pair of windows read Flash-Next cold TTFT about 5% and the 256K prefills 3-8% slower on release
2090.8.x (Radiance 2.9.0) than on 2030.8.0 (2.3.0). Is that a regression, and if so where does it come from?

## Method

`flashnext-parity.sh` workload (cold 27K TTFT, 44K document prefill, 256K prefills, decode at 1 and 6 streams, 8
sessions), stock power, placement policy on, one launch per arm, a fresh engine start each, whole-machine lease for the
window. Release builds: 2030.8.0, 2050.6.0, 2070.3.0 and the installed 2090.8.1, ABBA-style palindrome order (2030.8.0,
2050.6.0, 2070.3.0, 2090.8.1, 2070.3.0, 2050.6.0).

## Result: no reproducible gap

| build | cold TTFT s | document prefill tok/s |
|---|---|---|
| 2030.8.0 | 8.84 | 3658 |
| 2050.6.0 (1st / 2nd) | 8.82 / 8.85 | 3616 / 3635 |
| 2070.3.0 | 8.90 | 3590 |
| 2090.8.1 | 8.57 | 3631 |

The 256K prefills swing 5-10% between arms of the same build (2,815 to 3,186 tok/s) and cannot separate builds. The
earlier 2030.8.0 reading (cold TTFT 8.4 s) was the outlier; the same build reads 8.84 s here. Cold TTFT and document
prefill are level across all four pins. The apparent regression was day-to-day variation, not a change in the engine.

## Supporting observations

- Cold prefill runs 16 steps with identical token counts on every build; the per-step time differences seen in one
  window did not repeat.
- The gfx1201 prefill attention (103 instantiations) and the dense int8 GEMM the engine card dispatches for Flash-Next
  are instruction- and resource-identical between 2.5 and 2.9 (see the libr4d ISA evidence). Kernels that did change
  (IQR, fp8, MoE rows) sit on decode, narrow-row and helper paths.
- Settings around the shipped values, 2090.8.1, same workload: `max-num-batched-tokens` 1024 (cold 9.7 s, document
  3,238 tok/s) and 4096 (cold 9.4 s, 3,512) are both worse than 2048; helper `combine` off is much worse (cold
  10.6 s, decode 31.6 ms/step); speculative depth 4 and 5 are worse than 3 (decode 34.5 and 27.9 ms/step against
  24.1; acceptance falls); `mixed-step-target-ms` 75 gives no gain and a worse 8-session TTFT (28.2 s against 22.5 s);
  `prefill-interleave` 2 slows concurrent sessions (the scheduler holds prefills for two decode steps) and its
  single-stream slowdown did not separate from the base arm's own stalls. The shipped values stay.

## Not covered

Single launch per arm; whole-run counters carry no prefill-only seconds or host-gap counters, so a small real
difference below the 5-10% long-prefill swing cannot be excluded. A matched profile (engine per-op and helper stage
timing) was prepared and not run, because the headline numbers show no difference to attribute.
