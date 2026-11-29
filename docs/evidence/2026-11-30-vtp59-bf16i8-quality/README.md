# VTP59: bf16_i8 output quality of the shipped 4096-token step

Plan item VTP59. 2026-11-30 10:40 to 10:42 AEDT, installed bc-radiance-2030.12.3 (upstream v2.3.0), stock power, one
lease on all four cards. Another session's CPU test run was in progress at the start; the score does not depend on
timing. `bc-serve quality` (KL mode: one sequence, no speculation) against the stored bf16-weights reference on
`rad-kld-corpus-4`, 8,240 positions, as in `../2026-11-28-vtp59-post-bump-concurrency/`, whose scores were with fp8 KV.

Arms are copies of the release configs with stock power. The control is the previous setting:
`max-num-batched-tokens` 2048, and on the two-card layout also the default pipelined-prefill setting. The sealed
manifests record the 2048 or 4096 budget of each arm. Command in `run.sh.txt`.

| Layout | Step | Mean KLD | Median | p99 | p99.9 | Max | Top-1 | Perplexity (reference 7.160) |
|---|---|---|---|---|---|---|---|---|
| `qwen27b-tp3-q8` | 2048 | 0.000883 | 0.000298 | 0.0081 | 0.030 | 0.227 | 97.77% | 7.167 |
| `qwen27b-tp3-q8` | 4096 | 0.000836 | 0.000285 | 0.0073 | 0.030 | 0.227 | 97.85% | 7.170 |
| `qwen27b-2xtx` | 2048 | 0.001742 | 0.000639 | 0.0158 | 0.051 | 0.259 | 96.95% | 7.160 |
| `qwen27b-2xtx` | 4096 | 0.001738 | 0.000635 | 0.0158 | 0.051 | 0.259 | 96.97% | 7.161 |

**Both layouts pass** the 27B quality thresholds in `tools/lab/radiance/27b-native-kld.json` (`quality_gate`, 4096
against 2048; values in `summary.json`). One score an arm.

## Limits

The corpus is four documents of about 2,000 tokens each, one at a time, so the two step sizes differ only in how the
longer documents are split. This checks that the shipped step does not move quality on this corpus; it says nothing
about quality under concurrent batching, which KL mode does not run.
