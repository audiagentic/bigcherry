# bf16_i8 becomes the standard 27B KV cache

Owner decision, 2026-11-29: bf16 keys with int8 values (`bf16_i8`) is the standard KV cache. This note records what it
changes against fp8 on the two 27B models in daily use. The decision does not depend on every figure being better; each
figure that is worse is listed.

## Method

- Installed bc-radiance 2030.9.0; qwen27b-tp3-long-q8 (IQ8R) and -long-q6bc (our IQR-V4 6-bit); XTX, XTX, R9700.
- Each arm is a native YAML copy of the release config with the port and `stock` power changed; the bf16_i8 arm changes
  `kv-cache-dtype` only. One managed start and one gpu lease an arm, order fp8, bf16_i8, bf16_i8, fp8, 29 November 2026,
  11:06 to 12:05 AEDT.
- First token: one stream, distinct prompts of 2,052 / 8,132 / 32,471 tokens (3 each), 99,376 (2) and 253,796 (1).
  Concurrent: eight 8,132-token prompts at once, twice. Decode: 512-token prompts, 256 new tokens, 1/2/4/8 streams,
  two prompt seeds (7, 21), temperature 0. A cell is the mean of the two arms.
- Quality: `bc-serve quality`, no speculation, against the stored bf16-weights reference (rad-kld-corpus-4, 8,240
  positions), as in `../2026-11-29-tp3-27b-baseline-2030.8`. One score a cell. Both fp8 means repeat that note's.

## Quality against bf16

| Model, cache | Mean KLD | Median | p99 | p99.9 | Max | Top-1 | Perplexity ratio |
|---|---|---|---|---|---|---|---|
| q8 fp8 | 0.001454 | 0.000525 | 0.0126 | 0.043 | 0.093 | 97.33% | 1.0008 |
| q8 bf16_i8 | 0.000822 | 0.000284 | 0.0072 | 0.027 | **0.189** | 97.85% | **1.0011** |
| q6bc fp8 | 0.001923 | 0.000689 | 0.0153 | 0.064 | 0.257 | 96.81% | 1.0018 |
| q6bc bf16_i8 | 0.001209 | 0.000447 | 0.0109 | 0.030 | 0.226 | 97.28% | 1.0015 |

Mean KLD falls 43% (q8) and 37% (q6bc). Worse on q8: the largest single position (0.093 to 0.189) and the perplexity
ratio.

## Capacity: the cost

| Pool tokens a rank | fp8 | bf16_i8 | change |
|---|---|---|---|
| q8 | 1,442,448 (5.50 sessions of 262,144) | 942,016 (3.59) | -34.7% |
| q6bc | 1,520,912 (5.80) | 993,248 (3.79) | -34.7% |

## First token (ms), fp8 to bf16_i8

| Prompt | q8 | q6bc |
|---|---|---|
| 2K | 838 to 834 (-0.5%) | 784 to 786 (+0.3%) |
| 8K | 3,270 to 3,208 (-1.9%) | 3,082 to 3,148 (**+2.1%**) |
| 32K | 13,969 to 13,468 (-3.6%) | 13,198 to 13,142 (-0.4%) |
| 100K | 50,111 to 47,018 (-6.2%) | 48,499 to 45,678 (-5.8%) |
| 256K | 173,520 to 153,662 (-11.4%) | 169,699 to 149,648 (-11.8%) |
| 8 x 8K, last first token | 32,916 to 32,738 (-0.5%) | 33,383 to 33,117 (-0.8%) |

The two q6bc fp8 starts differ by 7 to 9% at 2K to 32K (751 to 816 ms, 2.95 to 3.22 s, 12.67 to 13.73 s), more than the
differences between caches there. The q6bc 8K figure shows no cache effect.

## Decode

| Streams | q8 ms/step | q8 tok/s | q6bc ms/step | q6bc tok/s |
|---|---|---|---|---|
| 1 | 20.48 to 20.32 | 124.1 to 137.4 | 22.28 to 22.05 | 114.9 to 108.8 (**-5.3%**) |
| 2 | 21.79 to 21.75 | 214.2 to 223.2 | 23.38 to 23.41 | 178.4 to 186.9 |
| 4 | 25.60 to 25.47 | 315.9 to 328.4 | 26.37 to 26.37 | 290.4 to 293.4 |
| 8 | 36.63 to 36.87 (+0.7%) | 411.2 to 412.7 | 37.78 to 37.08 | 368.8 to 368.6 |

ms a step is level. Aggregate tokens/s differs mostly through draft acceptance, which changes because the cache changes
the tokens drafted and scored at temperature 0.

The q6bc one-stream loss is draft acceptance only. The step is about 1% faster with bf16_i8 on both prompts, and both
accept fewer drafted tokens; each figure repeats in both arms of its cache:

| One stream | fp8 ms/step | bf16_i8 ms/step | fp8 acceptance | bf16_i8 acceptance |
|---|---|---|---|---|
| q6bc, seed 7 | 22.29, 22.27 | 22.06, 22.05 | 0.725 | 0.633 |
| q6bc, seed 21 | 22.30, 22.27 | 22.05, 22.04 | 0.577 | 0.515 |
| q8, seed 7 | 20.48, 20.47 | 20.33, 20.32 | 0.629 | 0.703, 0.699 |
| q8, seed 21 | 20.49, 20.49 | 20.29, 20.32 | 0.647 | 0.802 |

Two prompts cannot say whether q6bc acceptance is lower in general: it is level at 2 and 4 streams and higher at 8,
and q8 moves the other way.

## Start check of the other configs

2030.10.0, each new YAML with the port and `stock` power changed, one start each, 12:10 to 12:22 AEDT. Every config
started, answered, and completed 1 and 4 streams (1,500-token prompts on the 8,192-token layouts, 32,000 on the
262,144-token ones, 128 new tokens). Speed and quality were not compared with fp8 for these.

| Config | Pool tokens a rank | Sessions of its max length |
|---|---|---|
| qwen27b-tp3-long-q8 | 942,016 | 3.59 of 262,144 |
| qwen27b-tp3-long-q6bc | 993,248 | 3.79 of 262,144 |
| qwen27b-tp3-long-q6 | 976,448 | 3.72 of 262,144 |
| qwen27b-tp3-long-q4bc | 1,046,368 | 3.99 of 262,144 |
| qwen27b-tp3-q8-capacity | 942,016 | 3.59 of 262,144 |
| qwen27b-tp3-q8 | 110,800 | 13.53 of 8,192 |
| qwen27b-tp3-q6bc | 110,368 | 13.47 of 8,192 |
| qwen27b-2xtx | 49,152 | 6.00 of 8,192 (all 6) |

## Configs

- Every shipped 27B config now uses bf16_i8 under its existing name.
- `qwen27b-tp3-long-q8-bf16i8` and `-long-q6bc-bf16i8` are removed (they would duplicate the standard configs).
- fp8 is kept for capacity only, as `qwen27b-tp3-long-q8-fp8` and `-long-q6bc-fp8`.
- `qwen27b-tp3-long-q8-bf16` (16-bit keys and values) is unchanged and was not measured here.
- Flash-Next configs are unchanged.

Per-arm values are in `summary.json`. Raw run folders were not kept.
