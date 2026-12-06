# Qwen4-35B-A3B IQ4R-V4 + DFlash2 on one R9700 (2026-12-07)

Model: a third-party community build (Apache-2.0), file `qwen4-35b-a3b-iq4r-v4-df2.rad`, 42,790,420,480 bytes, sha256
`4c352ed3c09b60c9f5846059f29b21cf05da381ecc34822845ef3a1cf98924d1` (matches the hub's recorded etag). Its author's
speed and quality claims are not ours; every number below was measured here. Needs Radiance 2.5.0 or newer; measured on the
installed bc-radiance 2050.7.0. Models live under `<models-root>/qwen4-35B-A3B/rad/`.

Configs added: `qwen4-r9700-iq4r` (n-gram table on disk) and `qwen4-r9700-iq4r-ram` (in host RAM): one gfx1201 rank, no
helper, experts tiered to the host pool, int8 KV, 4 sessions of up to 393,216 tokens, DFlash2 at fixed depth 3.
Workload `decode-4stream` added (same generator as the 6-stream rows).

## Single card (R9700), 4 seqs x 393,216 tokens, int8 KV

| arm | 1 stream tok/s (engine) | 4 streams tok/s | acceptance | best ms/step | 2k / 64k prefill tok/s |
|---|---|---|---|---|---|
| depth 7, n-gram disk | 211.9 (230.9) | | 0.32 | 13.55 | 11.7k / 9.3k |
| depth 7, n-gram ram | 212.8 (231.2) | 423.8 | 0.29 | 13.62 | 11.8k / 9.3k |
| depth 3, n-gram ram | 214.5 (236.8) | 463.5 (459.5 in a second run) | 0.59 | 10.98 | 11.4k / 9.4k |

Admission: the plan admits 393,216 x 4 (KV 10,960 B/token); peak VRAM about 33.98 GB of 34.2 GB: tight for a production
config, leave headroom (or lower the context) before relying on it. The n-gram table is 20.5 GB when placed in RAM.
For comparison, the 3-card IQ8R floor arm gave 169 tok/s one stream, 307.5 at 4 streams.

Quality, KLD against the stock IQ8R reference (4 documents, 8,240 positions, no speculation): mean 0.0314, median 0.0109,
p99 0.274, top-1 agreement 0.916, perplexity ratio 0.99997. The IQ8R floor arm scored 0.0189 / 0.934 against the same reference.

## Tensor parallel 2 is slower (depth 3)

| layout | 1 stream tok/s | 4 streams tok/s |
|---|---|---|
| single R9700 (control, same lease) | 212.2 | 459.5 |
| tp2 on the two 7900 XTX | 40.4 | 60.8 |
| tp2 on one XTX + the R9700 | 38.6 | 54.0 |
| tp2 XTX pair + R9700 as expert helper | refused: the gfx1201 helper does not accept the IQ4R expert format |

Per-op profile (decode run, rank 0): total op time 16.5 s on tp2 against 3.5 s on one card; `moe_gemm_q` costs 491 us per call
on the gfx1100 rank (722 us on the other) against 67 us on the R9700; the all-reduce proper costs 38 us per call, while
`ar_gather_hc_write` (524 us) is mostly the faster rank waiting for the slower one. The 7x slower expert GEMM on gfx1100 is
the lever, not the link. Timings in this table were taken at host load of 3-6 (another build running).
