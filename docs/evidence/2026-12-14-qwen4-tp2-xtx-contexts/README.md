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
