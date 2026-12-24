# Qwen4-35B-A3B metrics

Back to [Qwen4-35B-A3B](../qwen4-35b-a3b.md).

## Current release

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). [Gate E](../../../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen4-tp2-xtx-iq8r | 291.9 | 5802 | 227.9 | 560.2 | 70.0 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. See the evidence for easy-prompt throughput, engine step counters, mixed-load TTFT and repeatability. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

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
