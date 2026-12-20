# Qwen4 decode is about 9% slower with the `efficient` power profile than at stock

Release bc-radiance 2090.34.0, config `qwen4-tp2-xtx-iq8r` (both gfx1100 cards, no helper), one session each, same prompts.
`efficient` is what an ordinary start applies (gfx1100: core clock capped at 2500 MHz, -125 mV); `stock` writes nothing to the cards.

| Profile | ms/step, 1 stream | ms/step, 4 streams | TTFT 8K | TTFT 16K |
|---|---:|---:|---:|---:|
| stock | 10.97 | 15.67 | 1.44 s | 2.90 s |
| efficient | 11.96 | 16.70 | 1.55 s | 3.12 s |

So `efficient` costs 9% a step on one stream and 7% on four. The 27B measurement
(`2026-11-30-27b-power-matrix`) found 2-4%; the cost differs by model. Board power was not measured here.

Stock figures of 2090.34.0 match 2090.30.12 at stock (10.99 ms), so there is no release regression.

## What to watch

- Gate E starts every layout at `stock`, so its figures are not what an ordinary start gives.
- Compare decode figures only between runs on the same profile. The start log names it (`power profile ... -> ...`).
- One run per arm, not interleaved, and the two runs did not share a stored plan.
