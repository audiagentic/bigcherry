# Native XTX prefill with six queries per KV head

The H256 page-16 reader uses the same 784-byte KV layout as [decode](../2026-12-28-glm11-packed-gqa6/README.md).
Its 24 waves process 64 query tokens per workgroup in tiles of 48 KV positions. For this geometry only, the host, device and scratch hook
count 48 workgroup processors on the XTX. The upstream template assumes 20. Both the standard and reduced
K prefetch variants used 76 private bytes and reported 18 VGPR spills. The standard variant was timed against
the current implementation. We did not time the 20-slot or reduced-prefetch alternatives.

## Correctness on one XTX

Use six query heads over one KV head unless specified, eight maximum sequences and a 1,048,576-token
context bound. Seed BF16 queries and keys, use a distinct INT8 value scale per 32 channels, reverse
the physical page order, and compare six query positions per sequence against FP64 attention.
The table averages the mean absolute errors per case and reports the largest individual error.

| Cases | Count | Current mean | Native mean | Current maximum | Native maximum |
|---|---:|---:|---:|---:|---:|
| Two KV heads | 2 | 0.0001245962 | 0.0001245873 | 0.00343427 | 0.00343427 |
| One sequence | 11 | 0.0000557080 | 0.0000556530 | 0.00256334 | 0.00256334 |
| Ragged pair | 10 | 0.0000595989 | 0.0000595989 | 0.00348267 | 0.00348267 |
| Mixed step | 2 | 0.0000490247 | 0.0000490013 | 0.00126736 | 0.00126736 |
| One third scratch | 3 | 0.0000386991 | 0.0000386095 | 0.00134634 | 0.00134634 |
| No scratch | 3 | 0.0000387305 | 0.0000387274 | 0.00134634 | 0.00134634 |

Queries spanned 11, 49, 64, 65, 512 and 2,048 tokens at contexts from 47 to 16,384.
The mixed steps started at `cu_q[0] = 3` and preserved all bytes in the three preceding rows.
All scratch guards remained intact. For a query bound of 2,048, the row requested 66,576,384 bytes
against 38,043,648 before, an increase of 27.21 MiB per XTX.

## Device time

Quiet XTX, one sequence and one KV head. Three warm-ups and 61 samples per cell, flushing 256 MiB
before each timed launch. Median microseconds appear in run order.

| Queries | Context | Current | Native | Native | Current |
|---:|---:|---:|---:|---:|---:|
| 32 | 16384 | 162.281 | 106.081 | 104.921 | 164.082 |
| 32 | 131072 | 922.409 | 411.364 | 413.404 | 919.969 |
| 512 | 16384 | 847.887 | 623.966 | 621.606 | 866.569 |
| 512 | 131072 | 6611.422 | 4851.046 | 4836.286 | 6611.424 |
| 2048 | 16384 | 3199.11 | 2422.543 | 2429.503 | 3193.351 |
| 48 | 122032 | 875.703 | 538.813 | 536.494 | 880.823 |

The last row reproduces the cached return below. We measured it separately after serving, in the
same current/native/native/current order with a fresh process per arm under one exclusive lease.
It took 38–39% less time. All five original cells took 24–55% less time.

## Three-card serving

One start per arm of qwen27b-tp3-long-q8 using a private copy of lane c3fc1ea081f304196bb6d023a042af83.
Only libr3d-bc changed (current f9cd9d21d0a1, native 73d6429693f1, SHA-256 prefixes).
The graph selected the packed prefill row in three bands. All three ranks retained 930,752 cache
tokens in both arms. All eight requests returned the expected shelf code. Each return reused
121,984 of 122,032 tokens, leaving 48 to process.

| Request | Current client ms | Native client ms | Current engine s | Native engine s |
|---|---:|---:|---:|---:|
| Cold | 60329.15 | 60306.10 | 60.32 | 60.30 |
| Return 1 | 94.13 | 103.20 | 0.08 | 0.07 |
| Return 2 | 86.41 | 87.20 | 0.07 | 0.07 |
| Return 3 | 78.99 | 90.46 | 0.07 | 0.07 |

No serving speedup was demonstrated. Client time to first token included sending the full request
and receiving the first streamed content. Native returns took 9.07, 0.79 and 11.47 ms longer by this
measure. The ranges overlap, and the engine logs round to 10 ms. The isolated measurement does
not explain the difference in client times.

All 7,833 previous device symbols were unchanged. The new prefill kernel and descriptor were the
only additions. The final build matched all 7,835 timed symbols. All 191 built-plugin tests passed.
