# Muse Glimmer 1.5 30B on three cards: all-reduce pieces and prefill chunk size

22 December 2026 (AEDT). Engine build `7ec07bbb` with the exact gqa-8 global attention plugin, two-piece pipelined
prefill on, stock power, temperature 0. Three cards are XTX, XTX, R9700 (`glimmer15-tp3-iq8r`'s ownership); two cards
are the XTX pair. One run per arm unless two figures are given. The arm configs listed no SpecDecodeHub gfx11 kernels,
which the shipped config does. [driver.py.txt](driver.py.txt) measures decode and prefill,
[mix_driver.py.txt](mix_driver.py.txt) the pause; each arm's rows are in the `.steps.jsonl` files.

## Cold prefill, tok/s at 33.7k / 132.4k prompt tokens

| Arm (file) | 33.7k | 132.4k |
| --- | --- | --- |
| Three cards, previous gqa-8 kernel, 4 pieces (`old-kernel`) | ~2250 | 1566 |
| Three cards, new kernel, 4 pieces, 2048 chunks (`new-kernel`) | 2497 | 2121 |
| + 8 pieces (`pieces8`) | 2600 | 2173 |
| 16 pieces (`pieces16`) | 2490 | 2101 |
| 8 pieces, 4096 chunks (`pieces8-chunk4096-a`, `-b`) | 2776, 2846 | 2478, 2507 |
| 8 pieces, 8192 chunks (`pieces8-chunk8192-a`, `-b`) | 2938, 2947 | 2610, 2627 |
| Two cards, 2048 chunks (`two-cards`) | 2530 | 2061 |
| Two cards, 4096 (`two-cards-chunk4096`) | 2602 | 2126 |
| Two cards, 8192 (`two-cards-chunk8192`) | 2638 | 2149 |

## Decode, ms per engine step, one / four streams

| Arm | one | four |
| --- | ---: | ---: |
| Three cards, `ffn=7424,7424,5120` | 25.7 | 35.6 |
| Two cards | 26.9 | 32.6 |
| Three cards, `ffn=6144,6144,7680` (`ffn-wide`, rejected) | 30.5 | 41.7 |

## Four running replies when a 34k-token prompt joins (`pauses-*`)

| Chunk | longest pause of the running replies |
| --- | ---: |
| 2048 | 1.2 s |
| 4096 | 2.5 s |
| 8192 | 4.7 s |
| 8192 with `mixed-step-target-ms: 1000` | 1.2 s (prefill 2928 / 2507) |

The joining prompt finished no sooner with larger chunks (22 to 33 s in every arm). `mixed-step-target-ms` is removed
in Radiance 2.12. `prefill-span: 4` gave 2344 / 2003 and was rejected: the pipeline runs serially when a checkpoint
lies inside the step.

## Three-card settings for Radiance 2.12

The three-card profile uses eight exchange pieces. The larger batch experiment below
measured lone prompts and a long prompt joining active replies. See the [burst comparison](../RUM66/README.md)
for simultaneous arrivals. KV stays at int8 and the feed-forward
split at 7424/7424/5120. The [two-card measurement](../2026-12-22-glimmer-draft-verify-block/README.md)
motivated block verification. The combined three-card test does not isolate that setting's effect.

## On Radiance 2.12

Three cards, 8 exchange pieces, draft verification in blocks, one pass per arm, 22 December 2026 (AEDT). The 8192 arm
sets `max-num-batched-tokens` and `checkpoint-interval` to 8192 (2048 in the other) and `busy-prefill-chunk: 2048`.

| Arm | 33.7k, three cold prompts, tok/s | 132k, tok/s | Longest pause of running replies | ms a step, 1 / 4 streams |
| --- | --- | ---: | ---: | --- |
| 2048 chunks | 2445, 2013, 2428 | 2086 | 1.25 s | 24.0 / 34.9 |
| 8192 chunks | 2883, 2960, 2934 | 2571 | 1.27 s | 24.3 / 35.0 |

Prefill is from build 319c31c1c (`212-prefill.log`); pause and decode are from build f0e814935
(`212-decode-and-pause.log`). Pipelined prefill crashed on f0e814935 (unfused operations);
fixed by da6e8fe00 and verified on the final build.
