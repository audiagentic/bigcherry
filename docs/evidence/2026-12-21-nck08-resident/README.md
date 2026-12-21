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
