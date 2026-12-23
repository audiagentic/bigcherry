# Qwen4-35B-A3B metrics

Back to [Qwen4-35B-A3B](../qwen4-35b-a3b.md).

## Current release

Published bundle [2120.9.1](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2120.9.1), 23 December 2026; upstream Radiance 2.12.0 (`45bdf760b6269c60f172a84ff5cad84107717569`). [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) records the previous bundle 2120.8.3; it does not establish results for 2120.9.1.

Exact-release throughput, latency, KLD, top-1 agreement, draft acceptance and long-context capacity have not been verified. Earlier measurements remain in the linked evidence and are not current-release comparisons.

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
