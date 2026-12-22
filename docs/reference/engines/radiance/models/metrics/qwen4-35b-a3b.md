# Qwen4-35B-A3B metrics

Back to [Qwen4-35B-A3B](../qwen4-35b-a3b.md).

## Current release

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `qwen4-tp2-xtx-iq8r` — IQ8R; two RX 7900 XTX (TP2), int8 KV; 262,144 tokens × 4 configured sessions; draft width 3. The configured window and session limits are not actual workload lengths.

The timed completion uses the five-token France-capital prompt immediately after a short canary. The [load driver](../../../../../../tools/lab/radiance/gate_e_load.py) warms up first, then uses 256 output tokens per request at temperature 0: repetitive number facts (easy) or eight distinct chat tasks (real). The single-stream arm runs four prompts sequentially; the aggregate arm runs eight together. Mixed load uses four 512-token chat completions and a long repeated-chat-task prompt generating 16 tokens.

| Client-side workload | Tokens/s |
| --- | ---: |
| 128-token temperature-0 completion, one stream | 250.3 |
| Easy-text load, one stream | 294.7 |
| Easy-text load, eight requests aggregate | 757.2 |
| Real-text load, one stream | 220.8 |
| Real-text load, eight requests aggregate | 525.1 |

| Engine decode, one stream | ms/step | Client completion tokens per engine step |
| --- | ---: | ---: |
| Easy text | 11.15 | 3.44 |
| Real text | 11.12 | 2.59 |

The long prompt's mixed-load first-token time was 5.19 s and the pause was 0.36 s; repeat checks passed 4/4 with no failures. Aggregate rates are not measured individual stream rates. The gate explicitly treats Qwen4 short prefill and start-time readings as functional only because of shared host load; no prefill rate is published. The gate does not establish cold-cache state, detailed load prompt lengths or per-stream rates in the retained summary.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

## Earlier records


Older releases or other settings; these are not current-release results.

- [IQ8R card layouts compared](../../../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) (2090.26.0): the XTX
  pair against an added R9700 helper, three-rank TP and one R9700; the RX 6900 XT cannot start as a Qwen4 helper.
- [Tiled expert weights](../../../../../evidence/2026-12-16-qwen4-tiled-expert-layout/README.md): kernel-level timing of
  the 64x128 tiled int8 expert GEMM against the row-major one.
- [Single R9700: n-gram placement and adaptive draft window](../../../../../evidence/2026-12-16-qwen4-iq4r-single-card-adaptive/README.md)
  (2090.27.1).
- [Single R9700: the authored host pool](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) (2090.27.3):
  17.4 ms a step with a 44 GiB authored pool against 11.3 ms with the stock pool.
- [Helper layouts](../../../../../evidence/2026-12-15-qwen4-helper-layouts/README.md) (2090.21.4 and 2090.22.0).
- [Context and draft depth on the XTX pair](../../../../../evidence/2026-12-14-qwen4-tp2-xtx-contexts/README.md)
  (2090.11.1 and 2090.13.1).

- [Older serving and quality measurements](../../../../../evidence/2026-12-16-qwen4-serving-summary/README.md) and [IQ4R quality comparison](../../../../../evidence/2026-12-07-qwen4-iq4r-single-card/README.md).
