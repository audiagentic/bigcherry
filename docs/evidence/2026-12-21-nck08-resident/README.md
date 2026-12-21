# Nano context and placement follow-up

Same Nano IQ8R head and MXFP4 body, draft off, BF16 KV, exact wire,
no helper. Four slots at 262144 and 2048-token chunks. Dense A then B
with 10/10/4 GDP and 1536/1536/1024 shared spans. Each XTX gets the
listed number of routed experts. The R9700 gets the remainder of 512.
These are diagnostic passes on a machine with a concurrent CPU build.
Use the [original protocol](../2026-12-21-nck08-ab/README.md) for the short workloads.

| XTX kernel | Arm | Per XTX | tok/s | Four tok/s | 8K s | 32K s | Pool tokens | R9700 H2D GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | A | 204 | 59.49 | 143.38 | 4.159 | 16.861 | 631072 | 0.00 |
| Grouped | B | 204 | 59.64 | 142.59 | 4.177 | 16.936 | 635056 | 0.00 |
| Grouped | A | 164 | 58.90 | 153.15 | 4.079 | 15.927 | 833472 | 41.26 |
| Grouped | B | 164 | 58.58 | 154.85 | 4.075 | 15.888 | 837440 | 43.78 |
| Native down prefill | A | 204 | 59.47 | 143.04 | 3.820 | 15.486 | 631072 | 0.00 |
| Native down prefill | B | 204 | 59.59 | 142.57 | 3.855 | 15.587 | 635056 | 0.00 |
| Native down prefill | A | 184 | 60.55 | 147.95 | 3.661 | 14.792 | 833472 | 0.00 |
| Native down prefill | B | 184 | 60.79 | 148.31 | 3.644 | 14.759 | 837440 | 0.00 |
| Native up and down prefill | A | 204 | 59.55 | 144.01 | 3.664 | 14.884 | 631072 | 0.00 |
| Native up and down prefill | B | 204 | 59.69 | 143.95 | 3.692 | 14.980 | 635056 | 0.00 |
| Native up and down prefill | A | 184 | 60.61 | 149.82 | 3.523 | 14.340 | 833472 | 0.00 |
| Native up and down prefill | B | 184 | 60.78 | 149.48 | 3.502 | 14.185 | 837440 | 0.00 |
| Grouped, per-rank sizing | A | 164 | 61.71 | 158.27 | 3.808 | 15.347 | 1048672 | 0.00 |
| Grouped, per-rank sizing | B | 164 | 61.97 | 158.69 | 3.827 | 15.395 | 1048672 | 0.00 |
| Managed baseline | A | 204 | 19.03 | 33.26 | 3.640 | 14.741 | 322224 | 0.00 |
| Managed baseline | B | 204 | 19.05 | 32.96 | 3.634 | 14.790 | 326304 | 0.00 |

Grouped used the optimized grouped port, including fused squared ReLU.
Native down prefill used libr3d's canonical grouped projection above
64 tokens on gfx1100 with the up projection still fused. The architecture
plugin SHA-256 matched the grouped control. Both used scratch linkage.
The managed baseline used the original XTX row, native owner and a warmup.
The owner revised the requested 8192 MiB host pool to zero after measurement.
Do not compare that pool size or its throughput directly with a scratch arm.

Reject the 164 split under common sizing. The larger R9700 was left with
about 8 GiB free while its experts crossed PCIe. The 1M one-slot diagnostic
allocated 1048624 tokens, 9.04 GiB of KV on rank 2. The 32256-token cold
prompt plus 387 generated tokens moved 63.74 GiB onto that rank. The last
three numbers were correct but reasoning and answer were concatenated in
plain completion text. Keep the failed score. Recheck using the actual
reasoning boundary in returned token IDs.

Local manual log set `nck-profile` includes `opt204-pair-wall` through
`opt164-three-wall`, `hy204-pair-wall` through `hy184-three-wall`,
`opt164-pair-depth`, and `q-ab`. None of these results qualify a release.

## Recheck with per-rank sizing

The last grouped pair used the same XTX kernel as the original grouped rows.
Only the engine allocation changed. With 164/164/184 experts the new plan
allocates 16382/16382/17680 MiB of weights and 46/46/9267 MiB of KV.
All three movers reported zero promotions, demotions and staged transfers.
The small throughput difference between A and B needs repeated measurements.
The native up and down experiment bypassed fused up on XTX prefill tiles
above 64 rows, saving about 3–4% on the 32K prompt at 184 per XTX.
See local runs `full{204,184}-{pair,three}-wall` and `res164-{pair,three}-wall`.

A fresh single-slot owner for each depth used the grouped A build with
per-rank sizing at 1048576, host pool 16384 MiB, seed 20261221 and the
token-ID scorer. All three cold requests returned all three facts in order.
All ranks reported zero expert traffic. A configured window and the number
of live sessions are separate measurements.

| Run | Prompt | Generated | TTFT s | Total s | Cached |
|---|---:|---:|---:|---:|---:|
| res164-pair-depth | 32256 | 284 | 15.67 | 20.32 | 0 |
| res164-pair-long | 261632 | 228 | 130.11 | 134.21 | 0 |
| million164-pair-depth | 1048064 | 272 | 596.26 | 602.24 | 0 |

The 1M run reached 1758 prompt tokens/s and 46.8 decode tokens/s. Retrieval
positions were 104806, 524032 and 943257. The engine reported zero KV stream
misses, zero streamed bytes, no preemptions and no stream overflow. Compare
the mixed arm against the same input SHA-256
`7645ee773b7a045b996c0738cfdc4b96f92d6e4e8676390b42c53e7d65f434ba`.
This is a single cold retrieval sample on a diagnostic engine.

## Four cold 32K sessions

Use the native down prefill A arm at 184/184/144 with 2048-token chunks and
four 262144-token slots. Send four distinct 31232-token prompts concurrently
with 1536 tokens of generation each. Local logs `hy184-pair-load` and
`overlap184-pair-load` include a sample stream and final summary in
`live.jsonl`. Wall tok/s includes all prefill time.

| Interleave | Wall tok/s | Peak decoding | All four decoding s | p95 TTFT s | Worst stream gap s | Last finish s |
|---|---:|---:|---:|---:|---:|---:|
| auto:1 | 53.07 | 3 | 0 | 86.11 | 0.95 | 115.77 |
| 0 | 64.87 | 4 | 36.22 | 57.82 | 1.89 | 94.71 |

Both had the same inter-token p50 and p95 histogram upper bounds of 25 and
50 ms. The worst client-visible pause almost doubled with interleaving off.
Test smaller busy chunks before selecting a latency-sensitive default.
Only the second trial demonstrated simultaneous decoding across all clients.

## XTX correctness screen

The selected real-container rad-kbench cases passed against libref on GPU 0.
The 16-token cap passed 75 cases, worst relative L2 1.261e-4. The 128-token
cap passed 119, worst relative L2 1.920e-4. These included the grouped latent
MXFP4 projections in both directions, fused clamped squared ReLU and GDP.
The 128-token run exercised 12 of 137 libr3d-bc rows. Coverage was filtered
to selected operators with one case per geometry and a 4096 MiB memory cap.
See local `bench/check16.md` and `bench/check128.md`. The full-model shapes
provide a control for testing the rank-local shapes separately.
