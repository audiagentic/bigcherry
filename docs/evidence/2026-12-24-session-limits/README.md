# Session limits, resident experts and host pool by layout

Owner rule (2026-12-23): allow 8 sessions, state no session length, and let one session use the model's maximum or the
whole cache. A session limit never comes down to keep experts on a card.

One start a layout on 2026-12-23 (UTC), 8 sessions, no `max-model-len`, releases bc-radiance 2120.10.0 to 2121.1.1. Each
start answered one short request and stopped cleanly. Model maximum is 1,048,576 tokens for every model here (27B and
Flash-Next with `yarn:4` over 262,144 trained positions). "Before" is the previous config: its stated session count and
length, and experts resident a card where a start at that length was recorded
([record](../2026-12-23-max-context-card-checks/README.md)). Host pool is what this start was given.

| Config | Before | Cache, tokens | Session limit | Experts on an engine card, before | Now | From host, now | Host pool, MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen27b-2xtx | 6 | 292,448 | 292,448 (cache; 351,568 on 2121.2.0) | dense | dense | dense | 6,898 |
| qwen27b-tp3-long-q8 | 8 | 930,752 | 930,752 (cache) | dense | dense | dense | 10,347 |
| qwen27b-tp3-long-q8-bf16 | 8 | 711,328 | 711,328 (cache) | dense | dense | dense | 10,347 |
| qwen27b-tp3-q8-capacity | 8 | 931,568 | 931,568 (cache) | dense | dense | dense | 10,347 |
| glimmer15-tp2-xtx-iq8r | 8 | 1,567,472 | 1,048,576 (model) | dense | dense | dense | 7,180 |
| glimmer15-tp3-iq8r | 8 | 3,695,424 | 1,048,576 (model) | dense | dense | dense | 10,770 |
| nemochonk-tp3-xtx | 4, stated 1,048,576 | 1,048,640 | 1,048,576 (model) | all | all | 0 | 55,008 |
| qwen4-tp2-xtx-iq4r | 4, stated 1,048,576 | 1,048,688 | 1,048,576 (model) | 7.62 GiB, all | 7.62 GiB, all | 0 | 0 |
| qwen4-tp2-xtx-iq8r | 4 x 262,144 | 1,048,688 | 1,048,576 (model) | 15.34 GiB, all | 11.56 of 15.34 GiB | 3.77 GiB | 35,222 |
| qwen4-r9700-iq4r | 4 x 393,216 | 1,048,644 | 1,048,576 (model) | 15.21 GiB, all | 13.26 of 15.20 GiB | 1.94 GiB | 18,764 |
| qwen4-tp2-xtx-iq8r-r9700-helper (candidate, not shipped) | new | 1,048,688 | 1,048,576 (model) |  | on the engine cards and the helper | 0.10 GiB | 4,702 |
| qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers (candidate, not shipped) | new | 1,048,688 | 1,048,576 (model) |  | on the engine cards and the helpers | 0 | 4,022 |
| flashnext-4gpu | 8 | 1,048,576 | 1,048,576 (YaRN) | 1.74 GiB at 262,144 | 6.04 GiB | 7.53 GiB | 12,034 |
| flashnext-4gpu-bf16i8 | 4 | 862,444 | 862,444 (cache) | not recorded | 2.48 GiB | 4.65 GiB | 4,773 |
| flashnext-2xtx | 8 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 5.78 GiB | 11.20 GiB | 15,861 |
| flashnext-2xtx-combine | 8 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 5.78 GiB | 11.20 GiB | 15,861 |
| flashnext-2xtx-rdna2-head | 8 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 6.14 GiB | 6.39 GiB | 10,922 |
| flashnext-2xtx-rdna2-tail | 8 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 6.39 GiB | 4.27 GiB | 8,665 |
| flashnext-2xtx-rdna2-tail-combine | 8 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 6.39 GiB | 4.27 GiB | 8,667 |
| flashnext-tp2xtx | 8 x 131,072 | 1,048,696 | 1,048,576 (YaRN) | not recorded | 8.04 GiB | 1.30 GiB | 19,356 |
| flashnext-tp2xtx-r9700 | 6 x 65,536 | 1,048,696 | 1,048,576 (YaRN) | 15.03 GiB | 8.04 GiB | 8.40 GiB | 34,620 |
| flashnext-r9700 | 1 x 8,192 | 1,048,576 | 1,048,576 (YaRN) | not recorded | 9.77 GiB | 49.50 GiB | 62,854 |

"Before" is a session count, with the stated length where one was stated.

`flashnext-4gpu-bf16i8` with its cache held at 1,048,576 tokens is refused at start: the experts would get 388,612,096
bytes, under the floor of 2,902,323,200. The config states no cache size, so the cache takes what fits and is the limit.

"Experts on an engine card" is what one engine card holds; on the helper layouts the helpers hold the rest. "From host"
is the weights a rank reads across PCIe from the pinned host pool. The engine's own "N% of it" line is not used here: it
is the experts' share of the card memory left for experts plus cache, not the share of the experts that are resident.

The NemoChonk row uses the 2026-12-24 [NCK27 launcher control](../../planning/completed/run-nemochonk-tp3/NCK27.md).
With a shared budget of 1,048,576 tokens, the engine reported 1,048,640 usable tokens after rounding.
All experts stayed resident across the 164/164/184 split. A direct engine start with an 8,192 MiB host pool had
reported 1,243,872 tokens without a stated budget. The launcher raised that pool to 18,336 MiB per rank.
Without the budget, the resulting 1,991,792-token cache left only 121 of 5,336 expert slots usable on the R9700.

## Short-text quality with and without YaRN: pass limit, written before the run

`yarn:4` applies to every request, also short ones. Arms on one layout and release: `rope-scaling: none` (reference)
against `yarn:4`, on `flashnext-4gpu` and `qwen27b-2xtx`. Corpus: 16 documents of 6,000 characters and four of 120,000
to 750,000 characters from the upstream Radiance tree; a long one is scored on its tail only. Pass, the bar proposed for
NCK04: mean KL at most 0.003, p99.9 at most 0.08, top-1 agreement at least 97 %. A miss does not change the owner's
rule; it goes to the owner with the numbers.

### flashnext-4gpu result: limit missed, limit not suited to this change

bc-radiance-2121.2.0, 181,846 positions: mean KL 0.256, p99.9 15.95, top-1 agreement 90.0 %, perplexity ratio (yarn / none)
0.967. The 16 short documents: mean KL 0.024 to 0.066, ratio 0.99 to 1.02. The four long documents (9,194 to 64,093
tokens, all inside the 262,144 trained positions): mean KL 0.29, 0.92, 0.21 and 0.065, ratio 0.94, 0.81, 1.01 and 1.01.

`yarn:4` changes the positions the model sees, so its output is meant to differ; KL says different, not worse. Plain KL on
this routed model also reads about 0.04 for any change of arithmetic. By position (bins of 4,096 tokens) no long document
has a step: KL follows the loss of the text. A retrieval test has to decide the quality question.

### qwen27b-2xtx result: limit missed

The same release, corpus and positions, on a dense model: mean KL 0.0133 (limit 0.003), p99.9 0.568 (0.08), top-1
agreement 97.00 % (at least 97 %), perplexity ratio (yarn / none) 1.0026. The 16 short documents: mean KL 0.0055 to 0.0138,
top-1 94.0 to 98.2 %, ratio 0.999 to 1.011. The four long documents: mean KL 0.0171, 0.0127, 0.0135 and 0.0152. This
model has no expert noise, so the difference is `yarn:4` itself: it changes output at all lengths and leaves perplexity
0.3 % higher.

## Owner decision, 2026-12-24: Flash-Next at 524,288 with yarn:2

After the KL results above, the owner set every Flash-Next layout to `kv-cache-tokens: 524288` and `rope-scaling: yarn:2`.
The table of limits and the depth check of Flash-Next in this record were made at 1,048,576 with `yarn:4` and do not
describe the shipped layouts. `qwen27b` and Qwen4 are unchanged.

## qwen27b-tp3-long-q8: prompt step 2,048 against 4,096

The removed layout had tuned its prompt step for eight clients. bc-radiance-2121.2.0, order A B B A, one start each,
5 repetitions of 512 prompt and 128 output tokens with eight clients.

| Step | tok/s, 8 clients | ms/step | TTFT max, s |
|---|---|---|---|
| 2,048 (shipped) | 231.9, 226.9 | 35.6, 35.1 | 2.89, 2.93 |
| 4,096 | 212.4, 237.4 | 38.0, 36.2 | 3.09, 2.67 |

The two settings do not differ beyond the spread of the 4,096 starts. The shipped 2,048 stays.

## Starts at 524,288 with yarn:2

bc-radiance-2121.2.0, one start of each engine shape, one short request, clean stop. All four started. The other six
Flash-Next layouts differ from these only in their helpers and were not started.

| Layout | Cache tokens | KV cache per card | Experts on an engine card | Host pool budget |
|---|---|---|---|---|
| flashnext-4gpu | 524,288 | 8.68 GiB | 13.43 GiB | 12.94 GiB |
| flashnext-4gpu-bf16i8 | 524,288 | 12.08 GiB | 11.34 GiB | 14.65 GiB |
| flashnext-r9700 | 524,288 | 8.68 GiB | 13.50 GiB | 62.58 GiB |
| flashnext-tp2xtx | 524,408 | 4.54 GiB | 12.32 GiB | 12.97 GiB |

## Speed against the previous layout

bc-radiance-2121.2.0, order A B B A, one start each.

`flashnext-4gpu`, main's file (no cache limit, 1,429,204 tokens, no YaRN) against this branch's (524,288, yarn:2).
"Filled" is after three prompts of about 99,400 tokens. 256 prompt and 256 output tokens.

| Cache, clients | tok/s main | tok/s new | ms/step main | ms/step new | draft acceptance main / new |
|---|---|---|---|---|---|
| empty, 1 | 143.7, 135.9 | 127.9, 127.4 | 19.39, 19.75 | 19.44, 19.50 | 0.70 / 0.57 |
| empty, 8 | 292.7, 294.6 | 274.9, 278.4 | 63.9, 64.2 | 65.7, 63.3 | 0.75 / 0.65 |
| filled, 1 | 130.4, 130.7 | 165.7, 164.9 | 19.40, 19.36 | 19.27, 19.29 | 0.60 / 0.88 |
| filled, 8 | 333.0, 332.9 | 290.3, 284.2 | 60.7, 60.7 | 62.9, 63.2 | 0.87 / 0.73 |

- One client: the step time is the same. tok/s goes both ways and follows draft acceptance.
- Eight clients: tok/s differs both ways with the text. The step time difference in the filled table is not a finding
  about the settings; see the separating runs below.
- The filling prompts took 29.1 to 29.9 s each on main's file and 28.1 to 28.3 s on the new one.

### Separating runs: the cache and yarn:2 apart

Two further starts with the same benches: **C** is the new file with `rope-scaling: none` (cache 524,288), **N** the new
file unchanged. Both then ran eight clients on six new prompt sets (seeds 41 to 46), two repetitions each.

Eight clients after the fill, repetitions 2 and 3 (tok/s / ms a step / draft acceptance):

| Arm | Repetition 2 | Repetition 3 |
|---|---|---|
| main, first start | 333.0 / 60.72 / 0.869 | 334.5 / 60.52 / 0.870 |
| main, second start | 332.9 / 60.65 / 0.868 | 333.0 / 60.77 / 0.870 |
| C | 309.1 / 59.94 / 0.816 | 309.1 / 60.00 / 0.817 |
| new, first start | 290.4 / 62.90 / 0.733 | 290.3 / 62.56 / 0.734 |
| new, second start | 289.8 / 62.86 / 0.734 | 277.4 / 63.20 / 0.732 |
| N | 290.7 / 62.55 / 0.734 | 287.1 / 63.40 / 0.736 |

- C did not write the same text as main at the same rope setting (acceptance 0.82 against 0.87; with one client and an
  empty cache 0.77 against 0.70). So C against main does not isolate the cost of the smaller cache. C's step was not
  longer than main's.
- One client, repetitions 2 to 4, where every step drafts exactly 3 tokens, so the step time does not depend on the
  text: filled, C 19.30 to 19.32 ms against main 19.32 to 19.48; empty, C 19.21 to 19.52 against 19.25 to 19.46
  (without one disturbed main repetition, 21.33).
- N repeats the new layout's two earlier starts.

C against N, repetition 2 of the new prompt sets (same memory, so the difference is `yarn:2`):

| Seed | C tok/s / ms / acceptance | N tok/s / ms / acceptance | tok/s, N against C |
|---|---|---|---|
| 41 | 271.3 / 59.52 / 0.699 | 308.5 / 63.39 / 0.801 | +13.7% |
| 42 | 272.9 / 65.49 / 0.689 | 292.6 / 63.94 / 0.736 | +7.2% |
| 43 | 287.4 / 65.17 / 0.715 | 271.6 / 66.42 / 0.591 | -5.5% |
| 44 | 286.3 / 64.46 / 0.718 | 286.1 / 64.26 / 0.702 | -0.1% |
| 45 | 282.2 / 65.31 / 0.716 | 284.4 / 64.95 / 0.705 | +0.8% |
| 46 | 286.0 / 63.24 / 0.747 | 283.9 / 62.78 / 0.739 | -0.8% |
| mean | 281.0 / 63.87 / 0.714 | 287.8 / 64.29 / 0.712 | +2.4% |

`yarn:2` costs no measurable speed here: mean tok/s is not lower, acceptance is the same and the step is 0.4 ms (0.7%)
longer. A single prompt set moves by up to 14% either way, so differences of a few percent are not resolved.

`flashnext-r9700`, `none` against `yarn:2`, both at 262,144, one client, 8 repetitions: 59.5 and 60.0 tok/s without,
58.0 and 60.6 with. No difference. The step read 27.6 and 27.3 ms without, 31.3 and 29.0 ms with, at acceptance 0.58
and 0.64. The single cold request after a start ran at 3.2 tok/s; repeated requests did not.

## Depth check at the new limit

`flashnext-4gpu` on bc-radiance 2121.1.1, one prompt of 1,027,274 tokens (98 % of the 1,048,576 served) with five keys at
5, 25, 50, 75 and 95 % ([depth.py](../2026-12-23-max-context-card-checks/depth.py)): 5 of 5 found, 472 s for the
request, clean stop. One prompt: it shows the depth is reachable, not that reasoning holds there.

## flashnext-r9700: prompt step 64 to 2048

At `max-num-batched-tokens: 64`, the smallest prompt piece, only one request ran at a time with eight clients. One start per
arm on bc-radiance-2121.2.0, 3 repetitions (the first is a warm-up), 256 prompt and 256 output tokens. Every arm ran 8
requests at once.

| Cache tokens | rope-scaling | 1 client tok/s | 8 clients tok/s | ms/step, 1 client (reps 2, 3) | Experts on card GiB | KV GiB | TTFT max, 8 clients s |
|---|---|---|---|---|---|---|---|
| 262,144 | none | 47.9 | 65.9 | 37.9, 28.7 | 17.72 | 5.20 | 15.4 |
| 1,048,576 (this layout) | yarn:4 | 38.0 | 61.6 | 50.1, 36.0 | 5.07 | 15.64 | 16.1 |
| 262,144 | yarn:4 | 39.9 | 62.8 | 46.8, 36.0 | 15.93 | 5.20 | 16.0 |

This table supports the step size only. It does not show what a larger cache or `yarn:4` costs: the engine lends unused
cache and arena memory to experts, so with an empty cache the two `yarn:4` arms had the same 9,910 expert slots (10,083
without it), and each arm has one start.
