# NemoChonk 16/8 cache: what the December scores show

16/8 means BF16 keys with INT8 values (`bf16_i8`). It was set aside in [NCK04](../../planning/completed/run-nemochonk-tp3/NCK04.md) for a mean KL of 0.0059 and 0.0065. Those scores do not show an accuracy loss, and they do not rule out a kernel fault. The test could not tell either from the model's normal reaction to a change in arithmetic.

No new card runs were made for this note. [scores.py](scores.py) lists every score that was kept, and [scores.tsv](scores.tsv) is its output: 138 comparisons over the same 7,104 positions of `rad-kld-corpus-4`, all by prefill.

## What 0.0059 was measured against

It is the distance between the IQ8R model with a 16/8 cache and the same model, build and three-card layout with a BF16 cache. It is not the distance to the native BF16 weights.

| Comparison, 7,104 positions | Mean KL | p99.9 | Top-1 |
|---|---:|---:|---:|
| 16/8 against BF16 cache, layout A, before the XTX barrier fix | 0.005895 | 0.1028 | 96.59% |
| 16/8 against BF16 cache, layout B, after the fix | 0.006474 | 0.1662 | 96.02% |
| Native FP8 cache against BF16 cache, R9700 alone | 0.006761 | 0.1203 | 96.06% |
| **BF16 cache in both arms:** native weights, layout A against R9700 alone | 0.005654 | 0.1295 | 96.51% |
| BF16 cache in both arms: native weights, layout B against R9700 alone | 0.005530 | 0.1108 | 96.48% |
| BF16 cache in both arms: IQ8R, A against R9700 alone, after the fix | 0.006373 | 0.1326 | 95.96% |
| BF16 cache in both arms: IQ8R, B against R9700 alone, after the fix | 0.006302 | 0.1191 | 96.04% |

In all, 102 of the kept scores compare a changed layout, kernel or helper with a BF16 cache in both arms, including the four above. They run from 0.0047 to 0.0068. Both 16/8 results lie inside that range. So does FP8, so its rejection has the same weakness.

The proposed limits of 0.003, 0.08 and 97% would also reject the shipped three-card layout.

## The first run also contained a kernel fault

The 0.0059 run was made before the missing wait in the XTX prefill kernel was found (NCK13). Until that fix, 14 repeats of an unchanged three-card setup differed from themselves by 0.0009 to 0.0041. After it, all six repeats gave 0.000000. The fault was in the GDP projection, not in the cache, and was present in both arms.

The 0.0065 run was made after the fix.

## Other models

| Model | 16/8 against BF16 cache | Same test, BF16 cache, arithmetic changed |
|---|---:|---:|
| Qwen 27B IQ8R, no routed experts | 0.000822 | not recorded |
| Glimmer TP2 | 0.002629 | not recorded |
| Flash-Next, routing free | 0.0382 | 0.0372 |
| Flash-Next, recorded routing replayed | 0.0074 | 0.0076 |
| NemoChonk, routing free | 0.0059, 0.0065 | 0.0047 to 0.0068 |

NemoChonk behaves like Flash-Next: small differences change which experts are chosen, and that sets the size of the KL. Sources: [27B](../2026-11-29-kv-bf16i8-standard/README.md), [Glimmer](../2026-12-22-glimmer-kv-kld), [Flash-Next](../2026-11-16-vtp44-generic-kv-layouts/FLASHNEXT-REPLAY.md).

## Distance to the native weights

On the 16-document set (4,202 positions) the IQ8R model with a BF16 cache is 0.00612 from the native BF16 weights on the R9700 alone and 0.00637 in layout A. On the older 7,104 positions the figures are 0.00648 and 0.00646. The [accepted test](../2026-12-22-nemochonk/README.md) compares two such distances. 16/8 was never scored that way.

## Not tested so far

- The packed GPU reader against the reference kernel. The record has a CPU test of the value loader and the reference, and a check that the reader compiles. The retrieval runs passed after the repair, but they do not compare numbers.
- Decode and draft verification. All KL scores are prefill.
- Selection at depth. The attention reads at most 2,048 selected tokens. Every scored document was shorter, so every token was always selected.

## Reproduce

```bash
python3 docs/evidence/2026-12-24-nck25-kv-quality/scores.py <work-root>/artifacts/logs/manual/nck-profile
```

[NCK25](../../planning/completed/run-nemochonk-tp3/NCK25.md) holds the tests that can settle it.

30 December 2026: the native conversion behind the `native13` rows was deleted to free space, as was a second copy of the NemoChonk conversion used for the expert ranking. Both can be made again from the original weights; the scores here stay valid.
