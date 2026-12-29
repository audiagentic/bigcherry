# RUM79: the 27B decode slowdown on Radiance 2.14.0 and its cause (29 December)

27B on three cards (two gfx1100, one gfx1201), one client, short completion prompts, 256 tokens each, four requests,
decode milliseconds per engine step. Stock power. 2.14.0 is the BigCherry candidate build before the fix.

## The loss

The comparison gate on a quiet host, confirmed by alternating old and new runs:

| 27B | 2130.9.0 | 2.14.0 candidate |
|---|---|---|
| Decode ms/step, one stream (easy) | 21.14 - 21.18 | 27.14 - 27.18 |
| Decode ms/step, eight streams (real) | 30.3 | 36.4 |
| Long prompt, first response s | 2.60 - 2.61 | 2.94 - 2.96 |
| Long context ms/step | 24.65 - 24.72 | 25.6 - 26.1 |

Long context was first timed at a host load of 6 to 9, against the limit of 2: 2130.9.0 24.3, 24.3, 24.9 and 2.14.0
25.4, 25.7, 26.7 ms/step. Those values are not counted; the quiet run above replaces them.

The other layouts measured in that window (Flash-Next, Qwen4) showed no loss.

## Narrowing it

| Run | 2130.9.0 | 2.14.0 |
|---|---|---|
| As shipped | 21.03 | 27.33 |
| Per-op timing on (turns recorded passes off) | 31.76 | 31.93 |
| Chained launches off | 23.41 | 40.10 |

With per-op timing on, every rank's kernel totals agree within 0.5 %, with the same call counts and the same idle time.
The gfx1100 ranks select the same kernels over the same row ranges in both builds. On the gfx1201 rank the ranges
differ because of our tile row: it removes the band cuts at 8, 32 and 128 rows, so decode there resolves in a 1-64 row
band, not 1-8. The earlier 2.14.0 build without that row is equally slow (27.19 ms/step), so the ranges are not the
cause. The 2130.9.0 exchange libraries could not be tried in 2.14.0
(plugin ABI 53 against 54).

## Where the time goes (rocprofv3 kernel trace, all cards)

The gap holds under the trace (22.15 against 28.56 ms/step).

- 33,460 three-card exchanges a run. The gfx1201 rank is the last to arrive at 6,586 of them on 2130.9.0 (345 ms in all
  behind the second card) and at 30,895 on 2.14.0 (1,597 ms).
- On the gfx1201 rank, a launch that waits for the one before it starts 3.48 us after it on 2130.9.0 and about 18.2 us
  on 2.14.0 (for example the fused multiply to the exchange: median 3.48 against 18.28 us, 30,464 launches). Kernel busy
  time on that rank grows by only 2.6 %. The gfx1100 ranks are unchanged.

## Cause

2.14.0 picks a spare queue for a new stream by hardware pipe parity; 2.13 took the first spare. Two probe builds that
differ from the candidate only in that host source file, each one untraced run:

| Probe | ms/step | Result |
|---|---|---|
| Restores the chain condition of 2.13 | 27.18 | ruled out |
| Takes the first spare queue, as 2.13 did | 21.21 | cause |

Then alternated: candidate 27.20, first spare 21.20, candidate 27.21, first spare 21.23 ms/step. Under rocprofv3 with the
first-spare pick the gfx1201 gap is 3.48 us again and that rank arrives last 6,568 times (344 ms), as on 2130.9.0.
No run faulted.

The probes show that the pick is the cause. They do not show why that queue's placement is slow on this card.

## Two faults found in the comparison gate

- The served model's name was cached by address, and the gate reuses one port for every layout, so a later layout was
  asked for the earlier model (HTTP 404).
- The switch check's prompt told the model to ignore prior tasks; Flash-Next refuses that on 2130.9.0 and 2.14.0 alike.
  It now asks for a code word, a different one in each leg.

## The final build (with the queue fix), quiet host

27B beside 2130.9.0: decode 21.17 ms/step one client (2130.9.0 21.1 - 21.2) and 30.96 eight clients, long prompt
2.59 s (2.60), long context 24.5 ms/step (24.7), quality identical (mean KL 0.007875, top-1 94.60), model switch passed.
Start line on the three cards: compute queues 6, 7 and 8, pipe parity 1, 0 other active queues on that parity on each
(the gfx1201 card is the third).

## Glimmer long prompt: a small loss, accepted (follow-up RUM82)

First response to a cold long prompt, seconds, eight readings:

| Order | Build | s |
|---|---|---|
| first | 2.14.0 | 2.577 |
| first | 2130.9.0 | 2.526 |
| pair 1 | 2130.9.0, 2.14.0, 2.14.0, 2130.9.0 | 2.546, 2.594, 2.554, 2.526 |
| pair 2 | 2130.9.0, 2.14.0 | 2.531, 2.564 |

The loss is about 0.04 s (under 2 %) and repeats. The lead accepted it with follow-up RUM82. Glimmer's speed, long
context and quality passed.

## Flash-Next, eight clients

63.1 ms a step on 2.14.0 is not a drop against the 55.8 of 2130.10.0: 2130.9.0 measured 59.8 to 63.6 in the alternating
pairs of the same session, and the step time there follows the tokens a step.

## NemoChonk on the final build

One-client decode, ms/step, the six alternating readings (quiet host):

| Order | Build | easy | real |
|---|---|---|---|
| 1 | 2130.9.0 | 12.03 | 11.61 |
| 2 | 2.14.0 | 12.13 | 11.75 |
| 3 | 2.14.0 | 12.13 | 11.75 |
| 4 | 2130.9.0 | 12.03 | 11.48 |
| 5 | 2130.9.0 | 12.05 | 11.48 |
| 6 | 2.14.0 | 12.12 | 11.74 |

A small repeatable loss (+0.7 % easy, +1.5 % real). Eight clients and the mixed load showed none; long prompt 1.613 s
passed. Accepted for this bump with follow-up RUM82.

Quality, mean / p99 KL / top-1: at step 2048 2.14.0 reads 0.00627 / 0.0428 / 96.28 and 2130.9.0 reads 1.8e-7 / 9.2e-7 /
100 (the reference's own step, so it scores zero there). At step 1024: 2.14.0 0.00658 / 0.0499 / 96.42, 2130.9.0
0.00608 / 0.0426 / 95.88. Perplexity 10.951 against 10.948 (step 2048) and 10.972 against 10.931 (step 1024); none of
the 1,468 positions where the reference is sure changed. Accepted (RUM80). Which kernel rounds differently is open.

The real-weight replay covered `moe_gemm`, `router`, `gdp_update`, `gdp_chunk` and `quant_act` on the RX 7900 XTX and R9700. Each card and build combination passed 286 checked cases with zero failures. Both builds had the same maximum relative L2 error against the reference library, 1.57 × 10⁻⁴. The replay skipped 28 cases and capped 2,185 per arm.

## Production layouts at stock power

These comparison runs measure the Radiance 2.14.0 candidate. Gate E of the published release will replace them. Decode figures are milliseconds per step. First response is seconds on a cold long prompt.

| Layout | Easy 1 | Easy 8 | Real 1 | Real 8 | First response |
|---|---:|---:|---:|---:|---:|
| qwen27b-tp3-long-q8 | 21.17 | 30.96 | 21.16 | 30.96 | 2.590 |
| glimmer15-tp3-iq8r-bf16i8 | 22.39 | 33.26 | 22.64 | 33.79 | 2.577 |
| flashnext-4gpu | 19.38 | 63.09 | 18.88 | 42.77 | 2.052 |
| qwen4-tp2-xtx-iq8r | 10.27 | 22.37 | 10.17 | 23.96 | 1.053 |
| nemochonk-tp3-xtx | 12.14 | 25.12 | 11.74 | 23.90 | 1.613 |

The five quick checks passed on the final build. Qwen4 initially asked for clarification on the second turn. The follow-up with an explicit recall request returned the expected word.

## Restore admission and queue choice

On three-card 27B, the waiter retried after free blocks fell from 1,139 to 1,073 and reclaimable blocks rose from 1,139 to 2,896. It reused 28,672 tokens and finished before the longer decode. The restored answer matched the VRAM control beside a decode. Both differed from solo text. Restoring alone matched the solo control. The queue change returned easy single-client decode to 21.17 ms per step.

## NemoChonk launch and result reuse

At 2,040 tokens and ten routes per token the native gfx1100 launcher refused the optional no_zero_tail hint. The wrapper now omits that hint above 640 routes and restores the previous zero fill for unread rows. Small launches retain the original argument list.

Between builds 35857e69 and 99e803e3 the engine and every runtime file except libr3d-bc.so were byte-identical. All 5,763 gfx1100 device symbols in that library matched. All five layouts selected identical instances and weight forms across 12 engine ranks. The helper binaries matched too. Only NemoChonk uses the changed host launcher, so it was measured again. Device code also matched 7fe2e7cf, the earlier Flash-Next quality build.

The comparison accepted Glimmer long-prompt time and NemoChonk single-client speed under RUM82 and NemoChonk quality under RUM80. Acceptance preserves the measured losses.
