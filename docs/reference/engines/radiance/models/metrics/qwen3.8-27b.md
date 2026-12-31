# Qwen3.8-27B metrics

Back to [Qwen3.8-27B](../qwen3.8-27b.md).

## Current release

The current published bundle is [2140.7.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.7.2) (31 December 2026 in Australia), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified. See the [retained release evidence](../../../../../evidence/2026-11-24-gate-e-runs/README.md) for earlier client throughput and separate engine step counters.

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
