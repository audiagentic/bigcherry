# Qwen4 on the TP2 7900 XTX pair at three context shapes (2026-12-14)

Release 2090.11.1, shipped `qwen4-tp2-xtx-iq4r` config, no helpers, stock power, whole-machine lease, a fresh measuring start per arm, one warm-up
then three decode runs and one run each at 2K, 8K and 32K prompt tokens. Arms: 65,536 x 4 sessions (the shipped shape), 393,216 x 4, 1,048,576 x 2,
then 65,536 x 4 again.

| arm | KV tokens (planned) | one-stream decode ms/step | tokens/step | client tok/s |
|---|---|---|---|---|
| 65,536 x 4 | 262,280 | 10.78 / 10.76 / 10.75 | 2.71 | 239 |
| 393,216 x 4 | planned for 4 sessions | 10.77 / 10.74 / 10.74 | 2.71 | 238 |
| 1,048,576 x 2 | 2,097,212 (11.46 GiB a rank) | 10.79 / 10.74 / 10.75 | 2.71 | 238 |
| 65,536 x 4 (repeat) | 262,280 | 10.78 / 10.76 / 10.76 | 2.71 | |

The decode step is identical across the three shapes, so a 1M-token session costs no decode speed on the pair, and two 1M sessions fit with every
expert resident. Draft acceptance 0.57 on this prompt. The previous record (13.4 ms/step, 2.78 tokens/step, release 2090.3.0) used a different
workload, so the 10.75 ms/step is a new baseline for this workload, not a like-for-like gain.

Not covered: the prefill rows (the driver reports engine step seconds that include decode, so prefill tok/s is not stated here), a long-context fill at
1M, concurrency above one stream, and any layout with helpers (RUM38 slice 3 and 5).

## Draft depth and where the step goes (2090.13.1)

Shipped config, one stream, 459-token prompt, 512 new tokens, balanced order, each depth-3 and depth-7 arm run twice:

| depth | ms/step | tokens/step | tok/s |
|---|---|---|---|
| 1 | 9.43 | 1.74 | 178 |
| 3 (shipped) | 10.76 | 2.71 | 239 |
| 7 | 12.19 | 2.81 | 220 |

Depth 3 stays. Per-op profile of one depth-3 arm (rank 0): hyper-connection ops 29% of the window (`hc_read` 18%, the two `ar_*hc_write` collectives about 10%), expert GEMMs 20%, dense GEMMs 22%.

`hc_read` runs twice per layer (before the mixer and before the MoE block), as two launches (down product, then up mix), 42.6 us per call in the step. Replayed alone on gfx1100 with cold weights: down product 9.9-10.5 us, up mix 10.7-11.1 us, 3.1 us dispatch gap between them, flat in rows 1 to 8, about 25 us per call. Both launches are latency bound (floor about 6 us each at the measured 507-703 GB/s cold read rate plus launch); about 18 us per call is in-step ordering that a replay cannot show. A smaller tile in the down product could save about 4 us per call at best, 3% of the step at most, so no bc-owned copy of the kernel is built. The collective writes (22-26 us per call) are bound by the host-memory flag handoff, not the 16 KB copy.
