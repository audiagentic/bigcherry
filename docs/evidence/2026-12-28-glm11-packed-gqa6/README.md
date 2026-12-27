# XTX packed decode at head size 256, six queries per KV head and 16 tokens per page

The native reader took 27.6–48.5% less device time than the current reader across nine cases in both orders. **No short-context serving gain was demonstrated.** Only the isolated reader was timed at long context.

## What changed

Row 23 retains its name, eligibility, priority and chain support. Both readers consume a 784-byte row. Keys use 512 bytes of BF16, then 256 signed value codes and eight FP16 scales, one per 32 codes. Page and head offsets are in bytes. The new XTX implementation scales the dot product after accumulation. It uses the XTX split rule when the requested split is zero. The stock template's split accessor always returns zero, so this instance reads the requested split for both launch and scratch.

The paired gfx1100 libraries shared 7,825 device symbols. None changed or disappeared. Four GQA6 entry points and their descriptors were added. This includes direct and chained launches at two and four waves, all with zero spills and zero private bytes. The old launcher still compiles with the shared prefill unit. Store, prefill, draft and R9700 implementations stay unchanged.

## Accuracy

One XTX, two KV heads, two sequences differing by one token, reversed pages and per-group value scales. Each arm covered query lengths 1–10, contexts 15, 16, 17, 47 and 257, causal and full attention, automatic splits and 8/16/32/64 overrides, direct and chained entry points. Compare every output element against FP64 attention over the same packed inputs. The separate store check found zero bad key rows or values across 160 rows.

| Form | Cases | Mean absolute error across elements | Maximum absolute error | Cases with higher mean than current | Cases with higher maximum |
|---|---:|---:|---:|---:|---:|
| Current | 1,000 | 0.000196259 | 0.00678538 | — | — |
| Scale queries first | 1,000 | 0.000196261 | 0.00678538 | 482 | 0 |
| Scale after accumulation | 1,000 | 0.000189077 | 0.00678538 | 0 | 10 |

The selected form reduced mean absolute error by 3.7%. For one causal input (two queries, context 16), peak error rose from 0.00330202 to 0.00465313. The same input accounts for ten cases across five split settings and both launch modes. The overall maximum stayed equal.

## Device time

Quiet XTX, chained launches, two sequences, two KV heads, three warm-ups then 61 samples per cell with a 256 MiB cache flush before each timed launch. The table gives median microseconds in run order.

| Queries | Context | Current | Native | Native | Current |
|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 57.561 | 41.681 | 41.841 | 60.241 |
| 4 | 2048 | 85.201 | 49.081 | 49.961 | 85.401 |
| 8 | 2048 | 98.842 | 52.32 | 50.881 | 98.721 |
| 1 | 16384 | 234.443 | 165.722 | 165.322 | 234.603 |
| 4 | 16384 | 250.844 | 174.362 | 174.962 | 253.443 |
| 8 | 16384 | 324.084 | 177.483 | 177.282 | 331.484 |
| 1 | 131072 | 1055.334 | 703.25 | 707.729 | 1053.812 |
| 4 | 131072 | 1333.618 | 712.929 | 709.489 | 1318.455 |
| 8 | 131072 | 1454.98 | 749.37 | 750.729 | 1431.896 |

## Serving

One fresh start per arm of qwen27b-tp3-long-q8. Both used the same private copy of lane c3fc1ea081f304196bb6d023a042af83 (Radiance sources matching main at 9b102e0fc) with the same engine, launcher and exchange libraries. Only libr3d-bc changed (SHA-256 prefixes 4b5ff0b973a30940 and 6c6191c625432577). Both graphs selected the row for two bands on rank zero. Both returned the expected shelf code cold and warm. The return reused 7,552 of 7,574 tokens.

Each client warmed a seeded 512-token prompt before requesting 256 tokens greedily. Both arms used the same seeds in the same order. Times divide elapsed request time by the engine step counter delta. Throughput sums client tokens per second.

| Clients | Steps current / native | ms per step current / native | tok/s current / native |
|---:|---:|---:|---:|
| 1 | 96 / 96 | 23.453 / 23.466 | 113.70 / 113.64 |
| 4 | 130 / 131 | 29.849 / 30.244 | 263.89 / 258.45 |
| 4 | 75 / 75 | 35.242 / 35.199 | 387.42 / 387.89 |
| 1 | 34 / 34 | 27.497 / 27.601 | 273.83 / 272.79 |

Single-client time increased by 0.05% and 0.38%. The first four-client pair ran a different number of steps and the second was nearly equal. This small sample does not establish a change in serving speed.
