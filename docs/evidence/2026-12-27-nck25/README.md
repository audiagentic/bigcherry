# NemoChonk shared cache, 27 December 2026

The 214/214/84 split gives the R9700 more room for attention. With 16/8 it held **2,665,024 shared tokens**, up from 1,048,640 with the previous explicit reservation. A single request remains limited to 1,048,576 tokens. This is an allocation measurement. No million-token accuracy claim follows from it.

## Setup and reproduction

Use Radiance 2.13.0 at `fdf733d9307ee462d1ac270973b7b7c18fde8609`. The measured build was `ee961c246278b421f7aab54e8266476f/3eb7547ad33c94a1a9bf8cd9d92631be` from BigCherry `98a5fc960` with the nck04-sparse-i8 experiment. Promotion puts that same patch in serving-core. Two 7900 XTX cards split dense FFN, the R9700 runs all 16 sparse query heads. The trunk stores BF16 keys and INT8 values with an FP16 scale per 32 values. The FP8 index and BF16 draft cache stay unchanged.

Run bc-serve on nemochonk-tp3-xtx with eight sessions, the stock power profile, four-piece exchange, adaptive depth 3, coupled block verification and automatic host KV. For B restore 164/164/184, BF16 and 1048576 requested tokens. For P change only B's cache dtype to bf16_i8. For C use 214/214/84, bf16_i8 and omit kv-cache-tokens. Use separate fresh work roots, then reuse C's first root and native config for replay.

## Capacity and speed

Each session passed the arithmetic canary and retrieved all three codes in a cold 32,256-token whole-record prompt (nck04_depth, nominal 32768, seed 7193). Use nck18_mtp with 128 tokens per request at 1, 4 and 8 clients. Values are aggregate wall tokens/s in client order. Prompt rates use the engine prompt timer. The runs used separate card leases on a shared host. They are short samples with adaptive draft depth, not isolated kernel timings.

| Run | Shared tokens | Prompt tok/s | T0 1 / 4 / 8 | T1 1 / 4 / 8 |
|---|---:|---:|---|---|
| P1 | 1048656 | 4048 | 193 / 420 / 633 | 207 / 416 / 643 |
| B1 | 1048640 | 4068 | 198 / 422 / 637 | 213 / 418 / 651 |
| B2 | 1048640 | 4165 | 197 / 438 / 640 | 211 / 426 / 645 |
| P2 | 1048656 | 4038 | 193 / 428 / 665 | 197 / 435 / 648 |
| C1 | 2665024 | 3794 | 183 / 389 / 583 | 197 / 403 / 599 |
| C2 | 2665024 | 3816 | 183 / 387 / 567 | 197 / 404 / 601 |
| C1 replay | 2665024 | 3791 | 183 / 391 / 600 | 192 / 406 / 591 |

The two fresh C runs lost about 7%, 10% and 10% at T0 versus B, and about 8% on the prompt. At the original split and reservation, packing alone reduced R9700 KV from 10.23 to 8.36 GiB. The rest of the capacity gain depends on changing placement and removing the cap.

C1's first measurement (8192 MiB host pool per rank), final measurement (18336 MiB), live start and stored-plan replay all targeted 2665036 tokens. Full 16-token pages yield 2665024. Both starts showed 6238/6238/2468 slab slots including 32 shadow slots on each rank, zero host weight bytes, 21.13 GiB R9700 KV and zero expert promotions or demotions. A separate P profile recorded 62 calls to each of eight packed sparse attention and eight packed store operations on rank 2. The draft layer used BF16.

## Correctness

Run tools/lab/radiance/nck25_test_k.cpp on gfx1201. All 145 cases passed. At the original split, compare P to a private BF16 control that writes the packed writer's rounded values back to BF16 and reads them through the ordinary reader. Two repeats of each agreed exactly across 7104 recorded positions on token IDs, full log probabilities, top entries and score records. Greedy 512-token outputs, cold retrieval and 64-token prefix returns agreed within each mode with drafting off and with three proposals. Each return reused 30720 tokens.

Use nck13_paired.py against native BF16 weights on the R9700, with B as baseline. Disable drafting and use one sequence for scoring. The long set uses the first 80000 characters of CPython 3.14 argparse, difflib, doctest, inspect, subprocess, tarfile, typing and zipfile/__init__, scoring the last 512 positions per file. These are code samples only. The paired intervals use 50000 document resamples. Positive KL or negative top-1 differences favour B.

| Set | Arm | Positions | Mean KL | Top-1 | KL difference [95%] | Top-1 difference in percentage points [95%] | B only / arm only |
|---|---|---:|---:|---:|---|---|---|
| short | B | 4202 | 0.0062923 | 96.740% | — | — | — |
| short | P | 4202 | 0.0062970 | 96.502% | 0.0000047 [-0.0004275, 0.0003628] | -0.2379819 [-0.7984537, 0.2982363] | 73 / 63 |
| short | C | 4202 | 0.0061716 | 96.549% | -0.0001207 [-0.0005159, 0.0002914] | -0.1903855 [-0.5811359, 0.1763668] | 74 / 66 |
| long | B | 4096 | 0.0042834 | 98.682% | — | — | — |
| long | P | 4096 | 0.0042739 | 98.779% | -0.0000095 [-0.0005175, 0.0006153] | 0.0976562 [-0.0488281, 0.2441406] | 23 / 27 |
| long | C | 4096 | 0.0041945 | 98.779% | -0.0000889 [-0.0003450, 0.0001474] | 0.0976562 [-0.1464844, 0.3173828] | 24 / 28 |

All intervals include zero. The measurements cannot rule out a small effect. The subsequent rad0146 promotion concerns n-gram loading and this model has no n-gram table.
