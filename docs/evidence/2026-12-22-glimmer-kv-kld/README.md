# Glimmer KV cache KLD (GLM09)

2026-12-22 (AEDT). Release bc-radiance 2110.12.0, Muse Glimmer 1.5 30B IQ8R, two RX 7900 XTX (TP2,
`glimmer15-tp2-xtx-iq8r` at stock power, vision tower option removed), long corpus, 146,329 positions. The reference is a
stored run with bf16 keys and values. `bc-serve quality` scored each KV form; the JSON files beside this page are its output.

| `kv-cache-dtype` | Mean KLD | p99 | p99.9 | Top-1 agreement | Perplexity ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 0.000000 | 0.00000 | 0.00000 | 1.00000 | 1.000000 |
| bf16_i8 | 0.002629 | 0.02034 | 0.08804 | 0.98558 | 1.000033 |
| i8 | 0.002905 | 0.02574 | 0.10595 | 0.98350 | 1.000174 |

The `bf16` row is a repeat of the reference form: top-1 agreement is 1 and the divergence is at the 1e-7 level.
16/8 (`bf16_i8`) is slightly closer to bf16 than int8 on every figure here. One corpus, one run per form. Speed was not
measured by this run.
