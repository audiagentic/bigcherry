# Qwen4-35B-A3B: serving summary of the three shipped configs (2026-12-16)

Session measurements of the three shipped Qwen4-35B-A3B configs on bc-radiance 2090.27.x, taken on the development host
with the GPUs named in each table. Every row went through the managed start (`bc-serve`) with the stream-bench set used
by the other 2026-12-16 Qwen4 records: decode twice at one stream, then 4 streams, then a cold 8K prompt and a cold
prompt of about 16K tokens. Decode is reported as engine milliseconds a step times tokens a step (the draft's accepted
tokens plus one), because single-stream tokens per second follows draft acceptance; the 4-stream figure is the
stream-bench aggregate (finite-batch makespan throughput, not an instantaneous rate). Time to first token is a latency,
not a prefill throughput. No quality run was part of these sessions.

## qwen4-tp2-xtx-iq8r

Two Radeon RX 7900 XTX (gfx1100) as tensor-parallel ranks 0 and 1, no helper. IQ8R + DFlash2 container, whole routed
experts per rank (`expert-split: "128,128"`), int8 KV, 4 sessions of up to 262,144 tokens (1,048,712 tokens of KV in all).
Release 2090.27.1, the first release with the Qwen4 IQ8R expert weights stored in 64x128 tiles
([kernel record](../2026-12-16-qwen4-tiled-expert-layout/README.md)).

| Measure | Value |
|---|---|
| Decode step, one stream | 11.03 to 11.11 ms |
| Tokens a step, one stream | 2 to 3 (draft depth 3) |
| Decode, one stream | about 180 tok/s |
| Decode, 4 streams | 328 tok/s aggregate (14.1 ms a step) |
| Time to first token, cold 8K prompt | 1.42 s |
| Time to first token, cold ~16K-token prompt | 4.87 s |

The decode step before the tiled layout was 13.6 ms (13.65 ms on 2090.26.0 in the
[layout comparison](../2026-12-16-qwen4-iq8r-layouts/README.md)). Time to first token did not change with the tiled
layout: the 16K-token prompt over 4.87 s is about 3,350 prompt tokens a second.

## qwen4-tp2-xtx-iq4r

Two Radeon RX 7900 XTX (gfx1100) as tensor-parallel ranks 0 and 1, no helper. IQ4R-V4 + DFlash2 container, int8 KV,
draft depth 3, 4 sessions of up to 65,536 tokens. Release 2090.27.5, managed start without an authored host pool: the
owner's plan derived a host pool of 0 MiB and kept the whole expert plane resident, 7.62 GiB a card.

| Measure | Value |
|---|---|
| Decode step, one stream | 10.78 ms |
| Tokens a step, one stream | 2.5 to 2.82 |
| Decode, one stream | 232 to 262 tok/s |
| Decode, 4 streams | 346 tok/s aggregate (13.2 ms a step) |
| Time to first token, cold 8K prompt | 1.45 s |
| Time to first token, cold ~16K-token prompt | 2.92 s |

## qwen4-r9700-iq4r

One Radeon AI PRO R9700 (gfx1201) as the only engine rank, no helper. IQ4R-V4 container with its built-in n-gram
embedding table in host RAM and the DFlash2 drafter, adaptive draft window over a block of 7, int8 KV, 4 sessions of up
to 393,216 tokens. Release 2090.27.5, managed start: host pool derived 0 MiB, 15.21 GiB of experts resident in VRAM,
KV cache about 11.3 GiB.

| Measure | Value |
|---|---|
| Decode step, one stream (two runs) | 11.33 ms, 11.19 ms |
| Tokens a step, one stream | 3.02 to 3.15 |
| Decode, one stream | 267 to 282 tok/s |
| Decode, 4 streams | 429 to 464 tok/s aggregate (about 15 ms a step) |
| Time to first token, cold 8K prompt | 0.86 s |
| Time to first token, cold ~16K-token prompt | 1.75 s |

History: before the host-pool sizing change of 2026-12-16 the same config ran at 17.4 ms a step, because an authored
44 GiB pinned pool displaced experts the card could keep
([host-pool record](../2026-12-16-qwen4-iq4r-host-pool/README.md)).

Quality of the IQ4R-V4 container (earlier record, not re-measured here): KL divergence against the stock IQ8R reference,
mean 0.0314 and top-1 agreement 0.916; the IQ8R floor arm scored 0.0189 and 0.934 against the same reference
([single-card record, 2026-12-07](../2026-12-07-qwen4-iq4r-single-card/README.md)).

## Not exercised

Prefill throughput as a separate workload (only time to first token was measured), longer prompts than about 16K tokens,
more than 4 streams, a quality run on these releases, and helper layouts.
