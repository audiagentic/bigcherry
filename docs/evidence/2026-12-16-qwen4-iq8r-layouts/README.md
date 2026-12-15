# Qwen4-35B-A3B IQ8R (DFlash2): which card layout is fastest

Release 2090.26.0, model `qwen4-35b-a3b-iq8r-df2.rad`, speculative depth 3, 64K sessions, experts tiered to the host pool, stored
derived heat (counts form). One fresh start per arm; decode with one stream (900 in, 128 out) and four streams (two repetitions),
cold prefill at 8K and 27K tokens. Single-stream tokens per second moves with draft acceptance (tokens per step 1.9-2.5), so the
decode comparison is milliseconds per step.

| Layout | Decode step (ms) | 1 stream (tok/s) | 4 streams (tok/s) | 8K TTFT (s) | 27K TTFT (s) |
|---|---:|---:|---:|---:|---:|
| tp2 on the two 7900 XTX, no helper | 13.65 | 141.2 | 287 | 1.43 | 4.85 |
| tp2 + R9700 head helper, 1 GiB budget | 13.71 | 141.6 | 308 | 1.45 | 4.94 |
| same, 4 GiB budget | 14.21 | 142.5 | 237 | 1.52 | 5.19 |
| same, 8 GiB budget | 14.80 | 128.1 | 261 | 1.63 | 5.52 |
| same, 16 GiB budget | 15.39 | 122.6 | 276 | 1.73 | 5.85 |
| tp3 (two XTX + R9700, experts split 86/86/84) | 14.35 | 109.7 | 242 | 1.67 | 5.70 |
| R9700 alone (experts tiered to host) | 36.06 | 52.6 | 190 | 3.43 | 11.50 |

## Reading

- Two XTX cards alone are about 2.7 times a single R9700 in single-stream decode and 2.4 times in prefill. Cards beyond the pair do not
  add speed at 8 bits.
- The R9700 as a head helper adds nothing at its smallest budget and costs more as its budget grows: +0.5, +1.1 and +1.7 ms per step for
  4, 8 and 16 GiB. The helper holds the coldest experts, so what grows with the budget is the number of layers it owns experts in;
  each such layer pays the per-layer hand-off every step whether or not a row routes there (about 52 us per added layer).
- A third tensor-parallel rank is 5% slower per step than two ranks and slower in prefill.
- The RX 6900 XT cannot be a helper for this model: its helper fails to prepare its GPU lane (the quantisation kernel requires a
  group of 256 and the card's kernel has 128), so a tail helper needs kernel work and the layout was not measured.
- No four-card tensor-parallel layout exists for Qwen4 (no four-rank contract; the 6900 XT has no engine kernels).
