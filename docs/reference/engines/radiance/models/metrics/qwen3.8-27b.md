# Qwen3.8-27B metrics

Back to [Qwen3.8-27B](../qwen3.8-27b.md).

## Current release

Published bundle [2130.6.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.6.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../../../evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `90b9e75e`) on its second run: the first failed when NemoChonk hung on its first request, seen once in 13 starts, deferred until it recurs ([RSC65](../../../../../../docs/planning/completed/run-serving-configuration/RSC65.md)). The [2130.1.0 measurements](../../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 206.9 | 2726 | 153.8 | 564.1 | 70.5 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 257.4 | 803.2 | 2.78 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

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
