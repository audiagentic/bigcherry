# qwen4-r9700-iq4r: experts in host RAM against a helper card, and cache size

`qwen4-r9700-iq4r` (IQ4R-V4 container on one Radeon AI PRO R9700), 8 sessions, `rope-scaling: none`, release
bc-radiance-2121.2.0, 2026-12-24. Two starts per arm, both shown. ms/step and tok/s use 256 prompt and 256 output
tokens, median of 3 repetitions; ms/step is for one client. The 32K column is the cold first request of 32,768 words
(54,148 tokens). Benchmark: `bigcherry.bench.stream_bench`, seed 11.

## Overflow experts in host RAM or on a helper, at 1,048,576 cache tokens

At this cache size 1.94 GiB of experts do not fit the R9700.

| Arm | ms/step, 1 client | tok/s, 8 clients | 32K cold, s | Experts read from host | R9700 VRAM free |
|---|---|---|---|---|---|
| host RAM (shipped) | 11.19, 11.23 | 865, 839 | 5.60, 5.61 | 1.94 GiB | 400 MiB |
| one RX 7900 XTX helper (1,221 experts, 1.95 GiB) | 18.84, 18.84 | 537, 517 | 10.74, 10.74 | 48 MiB | 398 MiB |
| RX 6900 XT helper | does not start | | | | |
| two XTX and the 6900 XT | does not start | | | | |

The XTX helper made a step 68 % slower and eight clients 38 % slower than host RAM. The helper's free VRAM was not
recorded.

The 6900 XT arms stop at planning: `expert (0,0): incompatible or unsupported pair/format iqr on gfx1030`. A test build
with a gfx1030 kernel for this format is a separate item.

**Correction, 2026-12-25: the helper held busy experts, so the helper row does not show what a helper costs (RSC58).** The
intent was the least used ones. The ranking came from a usage count file recorded on the IQ8R container of the same model
(same experts, another weight format), with each layer's counts inverted. The owner map already reserves the busiest
experts for the engine, so the inversion left the busy ones to the helper: 24 % of the calls by counts recorded later on
this layout, against 0.5 % for the least used. The host RAM row stands. Each helper's budget was capped at 2,048 MiB.

## Smaller cache, all experts on the card

| Cache tokens | ms/step, 1 client | tok/s, 8 clients | Experts read from host | R9700 VRAM free |
|---|---|---|---|---|
| 688,128 | 10.90, 10.89 | 857, 860 | none | 2.23 GiB |
| 860,160 | 11.38, 11.29 | 839, 844 | 48 MiB; the engine reports the whole expert plane resident | 936 MiB |

Arm order was 688,128 / 860,160 / 860,160 / 688,128. The 32K request was not measured for these two.
