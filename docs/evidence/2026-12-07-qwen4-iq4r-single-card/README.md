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

## Tensor parallel 2 (depth 3, n-gram table in host RAM)

| layout | 1 stream tok/s (engine) | 4 streams tok/s | best ms/step | 2k / 64k prefill tok/s |
|---|---|---|---|---|
| single R9700, depth 3 | 214.5 (236.8) | 463.5 | 10.98 | 11.7k / 9.4k |
| single R9700, depth 7 (control, same lease) | 213.4 (231.5) | 493.0 | 13.59 | 11.5k / 9.3k |
| tp2 on the two 7900 XTX | 174.7 (205.1) | 416.2 | 13.16 | 4.8k / 4.3k |
| tp2 on one XTX + the R9700 | 182.0 (214.6) | 434.4 | 13.19 | 5.1k / 4.5k |
| tp2 XTX pair + R9700 as expert helper | refused: the gfx1201 helper does not accept the IQR expert format (RUM38) | | | |

Host load was 3 to 5 at the start of each arm, so these are perturbed. A first attempt left the 19 GiB n-gram table in
each card's VRAM (no experts resident, 40 tok/s) and is not a comparison.

Per-op profile of the XTX pair (one stream, rank 0; total op time 4.86 s against 3.51 s on the single card): `moe_gemm_q`
54 us per call on gfx1100 (67 us on the R9700), so the expert kernel is not the cost; `hc_read` 69 us per call against
39 us (every call, same geometry, so it is a steady cost, not a pace-setter wait); the all-reduce-fused hc write ops add
about 0.5 s. The engine runs the tp2 collectives through pinned host memory (no P2P). At 2 to 8 rows the ops are
latency-bound, so a half shard does not halve the compute.
