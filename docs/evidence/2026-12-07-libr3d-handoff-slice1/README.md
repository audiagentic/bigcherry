# libr3d handoff, slice 1: results and decision (2026-12-07)

Slice 1 moved six bf16 rows from libr3 to the native libr3d on gfx1100 (`gemm_bf16_nt_m16`, `gemm_bf16_nt_m64`,
`gemm_bf16_nt_tiled`, `gemm_bf16_nt_bias_tiled`, `attn_dense_h128_bf16`, `attn_vit_h72_bf16`) and listed libr3d after
libr3 in the serving configs. **Decision: dropped.** The rows stay in libr3 and libr3d stays unlisted in serving
configs. Listing libr3d before `libr3_generic` is not neutral: libr3d rows displace generic-library bands.

All arms are served runs of the shipped serving configs (one launch per arm unless a row says otherwise), fresh engine
start per arm, temperature 0, four short prompts of 64 tokens for the text hash, decode from the one-stream workload,
7k prefill from one prompt. The KLD arms use one sequence, no speculation, the four-document corpus (8,240 positions)
and a full-vocabulary reference recorded from the stock control build; control scored against itself, and with pipelined
prefill off, are the noise floor.

## Layouts and op-band receipts (engine's own "kernel selection" line)

| layout | control | candidate (libr3d before generic) |
|---|---|---|
| Qwen4 (2 x 7900 XTX ranks, R9700 helper) | libr3 2894, libr3_generic 483 | libr3 2363, generic 443, libr3d 571 |
| Flash-Next (same layout) | libr3 3280, generic 500 | libr3 2695, generic 451, libr3d 634 |
| 27B, 2 ranks | libr3 3588, generic 393 | libr3 3284, generic 393, libr3d 304 |
| 27B, 3 ranks | libr3 3343, generic 393 | libr3 3039, generic 393, libr3d 304 |

Every layout declared and served. On Qwen4 and Flash-Next libr3d also takes 40 to 49 bands from `libr3_generic`.

## Qwen4: KLD bisect against the stock reference

`LIBR3KEEP_ROWS` keeps the named rows in libr3 (scratch build, not shipped); each arm is verified by its op-band line.

| arm | libr3 / generic / libr3d bands | mean KLD | median | p99 | max | top-1 | non-finite | KLD > 1 |
|---|---|---|---|---|---|---|---|---|
| control (self; pipelined prefill off is identical) | 2894 / 483 / none | 0 | 0 | 1e-6 | 2e-6 | 1.0000 | 0 | 0 |
| candidate (libr3d before generic) | 2141 / 294 / 400 | null | 0.0061 | 12.25 | 14.88 | 0.9178 | 8 | 164 (position 160 and 3998 to 4160) |
| `m16` kept | 2261 / 294 / 280 | null | 0.0061 | 12.30 | 14.91 | 0.9178 | 10 | 164, same stretch |
| `m64` + `bias_tiled` kept | 2501 / 294 / 40 | null | 0.0034 | 12.24 | 14.88 | 0.9277 | 8 | 166, same stretch |
| `attn_dense_h128` kept | 2141 / 294 / 400 | null | 0.0061 | 12.20 | 14.88 | 0.9178 | 10 | 164, same stretch |
| four gemm rows kept | 2501 / 294 / 40 | null | 0.0034 | 12.33 | 14.09 | 0.9277 | 7 | 166, same stretch |
| **Z1**: six rows kept, libr3d after `libr3_generic` | 2501 / 334 / none | 1.4e-7 | 0 | 0 | 0 | 1.0000 | 0 | 0 |
| **Z2**: six rows dropped, libr3d after generic | 2141 / 334 / 360 | 0.0174 | 0.0054 | 0.146 | 1.94 | 0.9380 | 0 | 2 |

(The KLD arms run the helper layout through the quality command, so their generic counts differ from the served runs above; compare arms within this table. The control row is the served-run count.)

- The wrong-output stretch (KLD up to 14.9, a few non-finite positions) survives keeping every moved row in libr3, and
  disappears when libr3d is listed after `libr3_generic`. So it comes from libr3d rows that displace generic bands, not
  from the six moved rows. The family is not identified.
- The remaining drift in Z2 (median 0.0054, top-1 0.938) is the size of the change from moving experts between kernels
  (Qwen4 with the helper nearly idle, below).

## Qwen4: decode and prefill (one stream, 7k prefill)

| arm | decode tok/s (engine) | 7k prefill s | text hash |
|---|---|---|---|
| control | 89.7 (99.2) | 1.89 | `0be8a54c943bec5c` |
| candidate | 93.7 (103.2) | 1.86 | `fd93fd654e5453d7` |

3 of 4 prompts differ between control and candidate.

## Flash-Next: decode and text hash by arm

| arm | libr3 / generic / libr3d bands | decode tok/s (one stream) | hash |
|---|---|---|---|
| control (4 launches over 3 sessions) | 3280 / 500 / none | 114.8, 114.9, 112.3, 115.0 | `7f2a1bc6b710d07d` |
| candidate (3 launches) | 2695 / 451 / 634 | 106.0, 106.1, 106.1 | `9c61a33cba01abb1` |
| Z1: six rows kept in libr3, libr3d after generic | 3280 / 500 / none | 112.6 | control |
| Z2: six rows dropped, libr3d after generic | 2695 / 500 / 585 | 95.1 | candidate |
| four gemm rows kept | 3253 / 451 / 76 | 103.8 | control |
| `m64` + `bias_tiled` kept | 3253 / 451 / 76 | 106.4 | control |
| `m16` kept | 2844 / 451 / 485 | 102.1, 104.5 | control |
| `attn_dense_h128` kept | 2695 / 451 / 634 | 106.2 | candidate |

The slowdown (about 7.5%, spread under 1% within an arm) appears in every arm where libr3d serves any bands and is
absent in Z1. Z2 shows the six rows served by libr3d are slower than libr3. The text difference follows the gemm rows
(`m16` in particular), not attention.

## 27B (two layouts)

| layout | decode tok/s control to candidate | 7k prefill s | text prompts differing |
|---|---|---|---|
| 2 ranks | 106.8 to 107.1 | 2.65 to 2.64 | 2 of 4 |
| 3 ranks | 122.6 to 129.4 (one launch each) | 2.64 to 2.66 | 1 of 4 |

## Vision probe

The image probe (red disc and green square, the answer must name both) stops the Qwen4 engine with HTTP 500, "the engine
stopped on an error and is not serving (called in the wrong phase)", as the first request on a fresh start. **The stock
control build fails the same way**, so this is not caused by libr3d: the multimodal encoder pass fails closed under
remote-MoE admission (tracked in RUM37).

## Qwen4 with engine-side experts (basis for RUM36)

The helper's `vram_budget_mib` is a plan input; the plan fills helper VRAM and engine KV first and leaves engine-side
expert capacity unused. One launch per arm, Qwen4 on the two 7900 XTX ranks with the R9700 head helper:

| arm (helper budget) | helper owns experts | engine expert plane per rank | 1 stream tok/s (engine) | 6 streams tok/s | 7k / 28k prefill s |
|---|---|---|---|---|---|
| derived (control) | 9838 | 0.64 GB | 87.5 (96.4) | 243.3 | 1.88 / 5.72 |
| 20000 MiB | 6564 | 5.87 GB | 87.0 (96.0) | 271.0 | 1.88 / 5.74 |
| 12000 MiB | 3938 | 10.07 GB | 100.0 (111.3) | 284.7 | 1.87 / 5.73 |
| 1024 MiB (the plan keeps every expert that fits) | 336 | 15.82 GB | 120.2 (135.1) | 316.8 | 1.79 / 5.45 |

- Engine step counters at one stream: 30.3 ms per decode step at 12000 MiB, 23.5 ms at 1024 MiB.
- KV is unchanged in every arm (7.18 GB planned, 1,048,724 tokens); the extra experts come out of unclaimed VRAM, which
  falls from 12.98 GiB to 95 MiB per card at 1024 MiB.
- KLD against the stock reference at 1024 MiB: mean 0.0185, median 0.0060, p99 0.150, max 1.28, top-1 0.934, no
  non-finite positions, two positions above 1. Placement changes which kernel computes an expert, so text is not
  bit-equal; the drift is the size of Z2's.
- Decode improves only as the remote share of routes nears zero (share served by the engine side, estimated from the
  live heat histogram: 0.39 at the derived plan, 0.95 at 20000 MiB with no one-stream gain, 0.996 at 12000 MiB).
- Flash-Next with a smaller context (4 sequences of 65,536 tokens) changed nothing in the plan and decode stayed within
  1.1%: no KV is freed there because the helpers are already full.

## Conclusion

- The six rows stay in libr3; libr3d stays unlisted in serving configs.
- Listing libr3d before `libr3_generic` displaces generic bands (40 to 49 per model): wrong output on Qwen4, 7.5% lower
  decode on Flash-Next. The libr3d rows responsible are unidentified and not reported upstream, since no serving
  config lists libr3d.
- Any later libr3d work needs per-op ordering that leaves generic bands alone, and a Qwen4 KLD arm and a Flash-Next
  decode arm against stock before it is called neutral.
