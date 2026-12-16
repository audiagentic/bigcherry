# Qwen4-35B-A3B metrics

Back to [Qwen4-35B-A3B](../qwen4-35b-a3b.md).

## Shipped configs, 2090.27.x

Session measurements through the managed start with the stream-bench set: decode twice at one stream, 4 streams,
then cold prompts of 8K and about 16K tokens. Decode is engine milliseconds a step times tokens a step (accepted draft
tokens plus one); single-stream tokens per second follows draft acceptance. The 4-stream figure is the stream-bench
aggregate (finite-batch makespan throughput). Time to first token is a latency; prefill throughput was not measured
as a separate workload. Source: [Qwen4 serving summary](../../../../../evidence/2026-12-16-qwen4-serving-summary/README.md).

| Config | Cards | Release | Decode step, 1 stream | Tokens a step | Decode, 1 stream | Decode, 4 streams | TTFT 8K | TTFT ~16K tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](../configs/qwen4-r9700-iq4r.md) | R9700 | 2090.27.5 | 11.19 to 11.33 ms | 3.02 to 3.15 | 267 to 282 tok/s | 429 to 464 tok/s (about 15 ms a step) | 0.86 s | 1.75 s |
| [qwen4-tp2-xtx-iq4r](../configs/qwen4-tp2-xtx-iq4r.md) | two XTX | 2090.27.5 | 10.78 ms | 2.5 to 2.82 | 232 to 262 tok/s | 346 tok/s (13.2 ms a step) | 1.45 s | 2.92 s |
| [qwen4-tp2-xtx-iq8r](../configs/qwen4-tp2-xtx-iq8r.md) | two XTX | 2090.27.1 | 11.03 to 11.11 ms | 2 to 3 | about 180 tok/s | 328 tok/s (14.1 ms a step) | 1.42 s | 4.87 s |

Memory plans of the measured starts: `qwen4-r9700-iq4r` host pool 0 MiB, 15.21 GiB of experts and about 11.3 GiB of
KV cache in VRAM; `qwen4-tp2-xtx-iq4r` (run without an authored host pool) host pool 0 MiB and the whole expert plane
in VRAM, 7.62 GiB a card; `qwen4-tp2-xtx-iq8r` 1,048,712 tokens of KV in all.

## Quality

KL divergence of the IQ4R-V4 container against the stock IQ8R reference (4 documents, 8,240 positions, no
speculation): mean 0.0314, top-1 agreement 0.916; the IQ8R floor arm scored 0.0189 and 0.934 against the same
reference. Measured on 2050.7.0 ([single-card record](../../../../../evidence/2026-12-07-qwen4-iq4r-single-card/README.md));
not repeated on 2090.27.x.

## Not measured on the current release

Prefill throughput as its own workload, prompts longer than about 16K tokens, more than 4 streams, and quality on
2090.27.x.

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
