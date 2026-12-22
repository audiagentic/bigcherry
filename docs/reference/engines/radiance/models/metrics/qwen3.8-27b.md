# Qwen3.8-27B metrics

Back to [Qwen3.8-27B](../qwen3.8-27b.md).

## Current release

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `qwen27b-tp3-q8` — IQ8R; two RX 7900 XTX + R9700 (TP3), bf16 keys / int8 values; 8,192 tokens × 8 configured sessions; draft width 7, reduced from two decoding sequences. The configured window and session limits are not actual workload lengths.

The timed completion uses the five-token France-capital prompt immediately after a short canary. The [load driver](../../../../../../tools/lab/radiance/gate_e_load.py) warms up first, then uses 256 output tokens per request at temperature 0: repetitive number facts (easy) or eight distinct chat tasks (real). The single-stream arm runs four prompts sequentially; the aggregate arm runs eight together. Mixed load uses four 512-token chat completions and a long repeated-chat-task prompt generating 16 tokens.

| Client-side workload | Tokens/s |
| --- | ---: |
| 128-token temperature-0 completion, one stream | 219.4 |
| Short prefill (~1,000 prompt tokens, one output token) | 2,696 |
| Easy-text load, one stream | 250.1 |
| Easy-text load, eight requests aggregate | 727.8 |
| Real-text load, one stream | 155.8 |
| Real-text load, eight requests aggregate | 511.4 |

| Engine decode, one stream | ms/step | Client completion tokens per engine step |
| --- | ---: | ---: |
| Easy text | 21.31 | 5.48 |
| Real text | 21.30 | 3.53 |

The long prompt's mixed-load first-token time was 3.09 s and the pause was 1.38 s; repeat checks passed 4/4 with no failures. Aggregate rates are not measured individual stream rates. The gate does not establish cold-cache state, detailed load prompt lengths or per-stream rates in the retained summary.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

## Earlier records


Older releases or other settings; these are not current-release results.

- [Draft depth 7 against 3](../../../../../evidence/2026-12-09-eng18-switch/README.md) (2060.8.2, `qwen27b-tp3-q8` and
  `qwen27b-tp3-long-q8`): one-request decode and 8-stream throughput.
- [Batched-token budget and pipelined prefill](../../../../../evidence/2026-11-28-vtp59-post-bump-concurrency/README.md)
  (2030.0.0, `qwen27b-tp3-q8` and `qwen27b-2xtx`).
- [KV cache formats compared](../../../../../evidence/2026-11-29-kv-bf16i8-standard/README.md): bf16_i8 against fp8
  and bf16.
- [Drafter window in checkpoints at long context](../../../../../evidence/2026-11-29-rsc21-draft-window-long/README.md)
  (2030.12.0).
- [Prefill governor](../../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md).
