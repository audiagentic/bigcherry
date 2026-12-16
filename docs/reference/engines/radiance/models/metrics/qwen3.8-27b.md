# Qwen3.8-27B metrics

Back to [Qwen3.8-27B](../qwen3.8-27b.md).

## Release gate, qwen27b-tp3-q8

Gate E installs each published bc-radiance release, starts [qwen27b-tp3-q8](../configs/qwen27b-tp3-q8.md) on
the XTX, XTX, R9700 layout, and times two single-stream requests: a 128-token completion at temperature 0 (decode,
completion tokens over wall seconds) and a prompt of about 1,000 tokens with one generated token (prefill). They check
each release against the last; they are not capacity or concurrency measurements. Rows of the 2090.27 series, from the
[Gate E log](../../../../../evidence/2026-11-24-gate-e-runs/README.md):

| Release | Decode, 1 stream (tok/s) | Prefill, about 1,000 tokens (tok/s) |
| --- | ---: | ---: |
| 2090.27.5 | 214.8 | 2,435 |
| 2090.27.4 | 208.0 | 2,422 |
| 2090.27.2 | 217.2 | 2,691 |
| 2090.27.1 | 210.8 | 2,507 |
| 2090.27.0 | 215.4 | 2,442 |

2090.27.3 has no Gate E row. One sample per release; the spread between releases with no 27B change (for example
2090.27.2 to 2090.27.4) shows the run-to-run noise of this gate.

## Not measured on the current release

Decode at more than one stream, time to first token at long prompts, prefill above about 1,000 tokens, and output
quality, for every 27B config. The other five configs have no current-release measurement.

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
