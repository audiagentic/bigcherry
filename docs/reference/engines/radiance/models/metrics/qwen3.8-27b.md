# Qwen3.8-27B metrics

Back to [Qwen3.8-27B](../qwen3.8-27b.md).

## Current release

Published bundle [2130.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.5.0), 27 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). Exact-bundle throughput, prefill, latency, KLD, reference top-1 agreement, draft acceptance and long-context concurrency are not yet qualified in the retained release evidence. The latest recorded [Gate E results](../../../../../evidence/2026-11-24-gate-e-runs/README.md) are for 2130.4.0, not 2130.5.0. The [2130.1.0 measurements](../../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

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
