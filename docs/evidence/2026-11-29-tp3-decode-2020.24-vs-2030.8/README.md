# Qwen3.8-27B TP3 decode: bc-radiance 2020.24.1 against 2030.8.1

Question: stored 2020.x decode figures (IQR-V4 6-bit 21.5 / 29.9 / 33.0 ms a step at 1 / 6 / 8 streams, IQ8R
20.25 / 28.9 / 32.0) read below the 2030.8.0 baseline's 8-stream figures (q6bc 37.95, q8 36.63). Has decode regressed?

Answer: no. In same-day pairs 2030.8.1 is level with or faster than 2020.24.1 in every cell. The baseline used the
`long` configs and the stored figures the short ones.

## Cohort

- XTX, XTX, R9700 (TP3), stock power, one managed start and one gpu lease an arm, 29 November 2026, 09:33 to 09:47 AEDT.
- Both releases were started from the same native YAML for each model: the 2030.8.1 short config with
  `max-num-batched-tokens` 2048 (the 2020.x value; the shipped 2030.8.1 q8 config has 4096), stock power and a test port.
- 512-token prompts, 256 new tokens, temperature 0, seeds 7, 21 and 42, after one unrecorded warm-up.
- Order A1 B1 B2 A2 for each model. An arm value is the median over seeds; a cell is the mean of its two arms.
- 2020.24.1: its release assets are gone (retention), so it is a local `radiance:stock:linux-radiance` lane build from
  a clone at the tag (engine sha256 `cbdafcd40a6d4d14`; the published archive's was `6f7d7dd8a5151057`).
  2030.8.1: the installed release (`9e5347893564fdcf`). The engine pin differs (Radiance 2.2.0 and 2.3.0).
- q8 is the same file in both. q6bc is the same file under a new name (2020.24.1's `...df2-w3.rad`, now
  `...bc-df2-tp3.rad`): its sha256, `9f6a91fa591d4fc6...`, equals the one in the stored 2020 and 2.3-bump quality records.

## Pairs

ms a decode step; decode tokens/s (decoded tokens over decode-step time); tokens a decode step. Each is
2020.24.1 then 2030.8.1.

| Model | Streams | ms/step | change | decode tok/s | tok/step |
|---|---|---|---|---|---|
| q8 | 1 | 20.42, 20.39 | -0.1% | 141.5, 141.8 | 2.89, 2.89 |
| q8 | 6 | 29.37, 28.71 | -2.2% | 502, 486 | 14.85, 14.01 |
| q8 | 8 | 33.11, 32.65 | -1.4% | 589, 583 | 19.49, 19.03 |
| q6bc | 1 | 23.25, 22.08 | -5.0% | 120.3, 126.6 | 2.80, 2.80 |
| q6bc | 6 | 31.79, 30.85 | -3.0% | 435, 436 | 13.82, 13.51 |
| q6bc | 8 | 35.59, 34.48 | -3.1% | 508, 516 | 18.02, 17.93 |

- One stream is repeatable to within 0.1 ms between arms. At 6 and 8 streams arms differ by up to 0.9 ms and draft
  acceptance moves tokens a step between runs, so the q8 changes there are inside the noise.
- Time to first token (largest in the batch, mean of arms): level at 1 stream; at 8 streams q8 2,220 and 2,307 ms,
  q6bc 2,207 and 2,210 ms. Mean running requests, which counts prefill too, are in `summary.json`.
- The 21.5 ms one-stream q6bc figure of the 2020.9-2020.12 series did not reproduce on 2020.24.1 here (23.25). That
  series used another harness workload (192 new tokens), so it is not a same-cohort comparison.

## Settings pair: short against long on 2030.8.1, q8

Order long, short, short, long; same prompts. `long` differs in `max-model-len` 262144 (short: 8192), the prefill
governor and prefill interleave 2.

| Streams | ms/step short, long | tok/step short, long | decode tok/s short, long |
|---|---|---|---|
| 1 | 20.38, 20.39 | 2.89, 2.89 | 141.8, 141.7 |
| 6 | 29.47, 31.80 | 14.69, 17.13 | 502, 540 |
| 8 | 33.42, 36.64 | 19.48, 23.11 | 581, 628 |

The `long` config takes more ms a step at 6 and 8 streams and decodes more tokens in each: more sessions take part in
each decode step (about 7.4 against 6.3 at 8 streams, estimated as tokens a step over 1 + 3 x draft acceptance). Its
decode tokens/s are about 8% higher. ms a step is not comparable between the two configs. This run does not say which
of the three settings causes it.
