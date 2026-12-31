# Qwen4-35B-A3B metrics

Back to [Qwen4-35B-A3B](../qwen4-35b-a3b.md).

## Current release

The current published bundle is [2140.7.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.7.2) (31 December 2026 in Australia), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified. See the [retained release evidence](../../../../../evidence/2026-11-24-gate-e-runs/README.md) for earlier client throughput and separate engine step counters.

## Earlier records

- [Three-card whole-expert scheduling controls](../../../../../evidence/2026-12-30-integrated-qwen/README.md), 30 December 2026: 2140.7.1 with matched 32K cache and drafting disabled for the controlled comparisons. These rates do not qualify 2140.7.2.


Older releases or other settings; these are not current-release results.

- [IQ8R card layouts compared](../../../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) (2090.26.0): the XTX
  pair against an added R9700 helper, three-rank TP and one R9700. The RX 6900 XT could not start as a helper then; it did on [23 December](../../../../../evidence/2026-12-23-qwen4-helper-layouts/README.md) where both helpers together made the model slower.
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
