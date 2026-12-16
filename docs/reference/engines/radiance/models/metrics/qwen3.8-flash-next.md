# Qwen3.8-Flash-Next metrics

Back to [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md).

## Release gate, flashnext-4gpu

Gate E installs each published bc-radiance release, starts [flashnext-4gpu](../configs/flashnext-4gpu.md) (R9700
engine, XTX pair and RX 6900 XT as helpers), and times two single-stream requests: a 128-token completion at
temperature 0 (decode, completion tokens over wall seconds) and a prompt of about 1,000 tokens with one generated token
(prefill). They check each release against the last; they are not capacity or concurrency measurements. Rows of the
2090.27 series, from the [Gate E log](../../../../../evidence/2026-11-24-gate-e-runs/README.md):

| Release | Decode, 1 stream (tok/s) | Prefill, about 1,000 tokens (tok/s) |
| --- | ---: | ---: |
| 2090.27.5 | 134.5 | 3,749 |
| 2090.27.4 | 134.4 | 3,836 |
| 2090.27.2 | 134.1 | 3,590 |
| 2090.27.1 | 134.5 | 3,812 |
| 2090.27.0 | 134.6 | 3,809 |

2090.27.3 has no Gate E row. One sample per release; none of 2090.27.1 to 2090.27.5 changed a Flash-Next path.

## Not measured on the current release

Decode at more than one stream, time to first token at long prompts, and output quality for `flashnext-4gpu`; every
measure for the other nine Flash-Next configs.

## Earlier records

Older releases; these are not current-release results.

- [Tail helper share](../../../../../evidence/2026-12-16-flashnext-tail-share/README.md) (2090.25.0, `flashnext-4gpu`
  with the RX 6900 XT owning 100% down to 10% of its budget, and `flashnext-2xtx` without it): cold 27K time to first
  token, one-stream decode step and 8-stream throughput. It is the evidence for the 25% tail share seeded for
  `flashnext-4gpu`.
- [Where a decode step goes](../../../../../evidence/2026-12-15-flashnext-step-split/README.md) (2090.25.0,
  `flashnext-4gpu`): engine kernel time, helper hand-off waits and expert units on the engine card.
- [Live-policy calibration values](../../../../../evidence/2026-12-15-flashnext-calibration-values/README.md)
  (2090.19.3 and 2090.22.0): cold 27K time to first token.
