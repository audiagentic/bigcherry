# NemoChonk heat placement on three cards

Keep the shipped order for general use. Heat order saved 223 ms on a cold 32K prompt. It yielded fewer output tokens per step on the six greedy prompts. Step time held steady. The four-client throughput intervals include zero.

## Test H

Provisional Radiance 2.12.1 build `6ad72360c2dbe9b2f65e3cd33d258ce4`, shipped `nemochonk-tp3-xtx` at stock settings, BF16 KV, adaptive block verification up to three tokens, host KV off. Two XTX cards and the R9700 owned 164, 164 and 184 experts per layer. All twelve starts reported 1,048,656 KV tokens, zero promotions, demotions and staged experts. The first block preceded a riser swap on the unused fourth card. Stock 32K time averaged 12.33 s before and 12.32 s immediately after.

Twenty separate short prompts covering programming, prose, languages and maths gave 2,387,280 decode selections with none dropped or unmapped. Divide the profiled trunk projection times by prefill plus decode routes per rank to get 7.121, 6.982 and 5.835 microseconds per route. Apply the NCK22 assignment and pair swaps to decode counts. In [the permutation](order.json), p[layer][new] gives the original expert. Move both projections and their scales, router rows and correction bias together across 28 trunk layers. Leave the draft layer alone. Trial SHA-256 `d9d11f2f958ed919d6311734924d16b44b507d8d0f0099ea007b845ad38cf760`.

A separate synchronized trace on held-out prompts predicted 1.98% and 2.42% less work on the slowest rank for four and sixteen rows. Timings below exclude profiling and tracing.

## Results

[Three blocks](blocks.json) each contain four starts in stock, heat, heat, stock order. Run nck18_mtp.py with 128 tokens and one then four clients at each temperature. Solo uses six Gate E prompts with seeds 7123 through 7128. Four clients run three waves. Follow with one uncached 32,768-token completion requesting one token. The 95% intervals use three paired percentage changes, each calculated from the two means within a block, with Student’s t and two degrees of freedom. They describe repeatability on these prompts only.

| Measure | Stock | Heat | Relative change and 95% interval |
|---|---:|---:|---:|
| Cold 32K seconds | 12.327 | 12.104 | −1.81% [−1.94, −1.68] |
| Greedy solo tok/s | 187.10 | 182.70 | −2.35% [−2.86, −1.84] |
| Greedy four tok/s | 374.02 | 372.19 | −0.49% [−1.36, +0.38] |
| Temperature 1 solo tok/s | 199.62 | 201.78 | +1.09% [−1.03, +3.21] |
| Temperature 1 four tok/s | 366.64 | 377.69 | +3.03% [−3.34, +9.40] |

Greedy solo took 11.269 versus 11.256 ms per step at mean depth 3 in both arms. Draft acceptance fell from 46.6% to 44.4% and output per step from 2.384 to 2.309. Expert order can change routing ties and generated continuations. The sample shows no slowdown in the underlying steps. Greedy four-client mean verification depth moved from 2.109 to 1.797.

## Quality

Both orders pass NCK07. Use the [16-document corpus and native trunk](../2026-12-22-nemochonk/README.md) with drafting off, 8192 context and batch 2048. Record native once and each order on one and three cards. Compare each TP3 recording against native using nck13_paired.py --gate with its own TP1 baseline. The [paired scores](quality.json) include a cross-check of heat against stock TP1. The two TP1 logp.f16 files were byte identical.

Over 4,202 positions, stock and heat had mean KL 0.006370 and 0.006117, p99.9 KL 0.11622 and 0.08705, and top-1 agreement 96.86% and 96.98%. Heat relative to stock TP1 gained five matching positions (69 versus 64 exclusive matches). The paired 95% intervals include zero for mean KL and top-1 agreement. These measurements do not establish a quality advantage.
