# Qwen4-35B IQ4R with remote-expert helpers: first start and first comparison (RUM38)

Release bc-radiance 2090.21.4, stock power. Qwen4-35B-A3B IQ4R-V4 with DFlash2 depth 3. Each layout ran control, helper, control.
The controls are the same engine cards with no helper. In both helper arms the helpers owned all 10,240 experts and the engine
held none, with a flat heat seed.

| layout | arm | decode 1 stream tok/s | ms/step | decode 4 streams tok/s | TTFT 8k ms | TTFT 27k ms |
|---|---|---|---|---|---|---|
| a: two gfx1100 engine | no helper (2 runs) | 228.9 / 229.0 | 10.75 / 10.76 | 595 / 604 | 1105 / 1102 | 2712 / 2708 |
| a: + gfx1201 helper | helper (1 run) | 95.1 | 26.55 | 256 | 1535 | 3730 |
| b: one gfx1201 engine | no helper (2 runs) | 154.0 / 153.7 | 16.77 / 16.79 | 413 / 416 | 726 / 719 | 1702 / 1711 |
| b: + two gfx1100 helpers | helper (1 run) | 95.9 | 25.18 | 300 | 1700 | 4045 |

Decode-path logprobs, 8 prompts, compared up to the first divergence. The two controls of each layout are identical
(KL 0, top-1 100%).

| layout | shared tokens | top-1 agreement | KL mean | KL median | KL p99 | KL max |
|---|---|---|---|---|---|---|
| a helper vs control | 508 | 98.6% | 2.5e-2 | 3.4e-6 | 0.17 | 9.2 |
| b helper vs control | 411 | 98.0% | 1.0e-2 | 8.2e-6 | 0.21 | 0.69 |

- Both helper layouts start and serve. Both are slower than no helper on every measure here.
- Output is not shown to be correct. The helper runs the other architecture's IQR rows, so bit equality is not expected, but the
  zero control floor cannot tell rounding from an error, and layout a has one large outlier (KL 9.2).
- Not measured: a split where the engine holds most experts, and per-layer handoff time.

## Correction: the KL 9.2 outlier was the comparison, not the helper

The capture kept each token's top list as a table keyed by the token's text. Two vocabulary ids can print as the same text;
the lower one then replaced the higher. At the reported outlier (prompt 5, token 240) both control runs held -15.17 for the
`" "` they had chosen at -0.17, and the helper run held the right value. `decode_logprobs.py` now adds such entries.

The same captures compared again, with each chosen token's recorded logprob put back where the table had lost it. The
first row is the yardstick: two no-helper runs on different engine cards, which differ by ordinary kernel rounding.

| comparison | shared tokens | top-1 agreement | KL mean | KL p99 | KL max | tokens with KL > 0.5 |
|---|---|---|---|---|---|---|
| no helper, layout a vs layout b engine | 505 | 98.6% | 6.6e-3 | 0.12 | 0.65 | 1 |
| a helper vs a control | 508 | 98.6% | 6.5e-3 | 0.13 | 0.48 | 0 |
| b helper vs b control | 411 | 98.0% | 1.0e-2 | 0.21 | 0.69 | 1 |

The helper arms differ from their controls about as much as the two engines differ from each other. This does not show the
hand-off exact: a fault smaller than cross-card rounding would not be visible here, and each helper arm ran once.


## Engine-first split (layout a, bc-radiance 2090.22.0)

The helper capped at 4096 MiB of experts (`budget-mib`): it owns 2,502 experts, each engine card holds 5.76 GiB of the rest.
Flat heat seed, one run; the control is the run above on 2090.21.4.

| arm | decode 1 stream tok/s | ms/step | decode 4 streams tok/s | TTFT 8k ms | TTFT 27k ms |
|---|---|---|---|---|---|
| no helper | 218.6 | 10.76 | 591 | 1105 | 2712 |
| helper owns all | 92.5 | 26.55 | 254 | 1535 | 3730 |
| engine-first | 165.7 | 14.38 | 389 | 1294 | 3158 |

Medians over the decode runs. Logprobs against the control: 661 shared tokens, top-1 98.8%, KL mean 8.9e-3, max 1.03.
The two-pass plan was refused for this cap (`owned-expert selection refused`) and the start used the single-pass plan.

## Handoff trace (layout a, per layer, decode steps of 4 rows, medians)

Lane build of main with the lane-trace lab experiment (PR #2917). Tracing changed decode by under 1% (167.8 vs 168.3 tok/s).

| | helper owns all | engine-first |
|---|---|---|
| layers that call the helper | all 40 | about 3% of layer steps |
| experts routed to the helper per call | 32 | 1 |
| helper request time (µs) | 362 | 719 |
| engine wait per call (µs) | 396 | 906 |
| engine local work between publish and wait (µs) | 24 | 77 |

- Helper owns all: 40 x 396 µs is 16 ms, the whole slowdown against no helper (10.8 to 26.9 ms a step).
- A sparse request is slower than a dense one, and slower the longer the helper sat idle before it (about 520 µs after a
  1-2 ms gap, 930 µs after 5-20 ms).
- `power-save: false` on the helper (confirmed in the manifest) did not change it: helper request 731 µs against 684 µs in
  the same session's baseline. The helper card's sampled core clock still dropped to zero between calls in both runs.
- Not known: how much is clock ramp and how much host-side work; the native IQR path has no stage stamps.
- `queue-warm` in `x-bigcherry.helper` was accepted but did not reach the manifest; that run was discarded.

## Cost of a handed-off layer (layout a, bc-radiance 2090.23.2 and 2090.24.0)

Decode step time against the number of layers where the helper owns an expert (hot-first heat file, so the helper holds the
rarely used experts and almost never receives a route):

| helper cap | experts owned | layers with a helper expert | decode tok/s | ms/step |
|---|---|---|---|---|
| none | 0 | 0 | 219 | 10.76 |
| 256 MiB | 156 | 6 | 210 | 11.11 |
| 4096 MiB | 2,502 | 40 | 171 | 13.28 |

That is about 58-64 µs per handed-off layer per step, independent of helper calls.

Dispatch timestamps (one pass in eight, 156 chains, 256 MiB arm), median per layer: publish 13 µs, re-scatter 3 µs,
inject-prepare 5 µs, inject 1.3 µs, finish 1.8 µs, about 25-28 µs of kernel time, plus about 3.2 µs of gap before each of the
five ordered dispatches (16 µs), about 44 µs of the measured 58 µs. No single operation dominates.

The helper's own input copy (host to card from pageable memory) was 179 µs a call with the helper busy and 582 µs after
idle; pinned buffers took it to 2 µs, and helper-holds-all decode went from 93 to 118 tok/s.

## Qwen4 on three cards (tp 3) against two (tp 2), bc-radiance 2090.25.0

Same prompts (900 tokens, 128 generated, three runs) and an 8K prompt, no helper, one stream, one window. The tp 3 arm is the
tp 2 config with cards 0-2, tp 3 and a gfx1201 rank added.

| | tp 2 (two gfx1100) | tp 3 (two gfx1100 + gfx1201) |
|---|---|---|
| step | 10.8 ms | 12.7 ms |
| decode tok/s | 175-197 | 125-140 |
| tokens accepted per step | 2.5-2.8 | 2.0-2.2 |
| 8K time to first token | 1.46 s | 1.67 s |
| host pool the plan needs | 10.4 GiB | 7.6 GiB |

tp 3 starts and serves, but a step takes 2 ms longer: the model has about 3B active parameters, so the weight reads are a
small part of the step and the extra rank adds an all-reduce to each of the 80 per step. The 27B dense model, where the weight
reads dominate, is the case tp 3 pays for.

## Two Qwen4 engines on separate cards, bc-radiance 2090.25.0

One engine on the two gfx1100 cards (tp 2) and one on the gfx1201 card alone, each a full copy of the model with its own
host pool, four sessions each, no helper and no shared state. Four streams per engine (900-token prompt, 128 generated,
two reps; the figures include prompt reading), each engine alone and then both at once:

| aggregate decode tok/s | gfx1100 pair (tp 2) | gfx1201 alone | total |
|---|---|---|---|
| alone, first pass | 362 | 337 | 698 |
| alone, second pass | 331 | 390 | 721 |
| both at once | 338 | 388 | 726 |

Running both loses nothing against running each alone (the run-to-run spread is about 8%), so the host memory, the PCIe link
and the CPU threads are not a limit at this load. The pair alone gave about 346 on average, so the second engine doubles the
total. One stream is not faster; the gain is eight sessions served by two engines. A front end that places each session on one
engine does not exist yet.
