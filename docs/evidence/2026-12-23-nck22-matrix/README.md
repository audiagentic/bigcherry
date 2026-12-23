# NemoChonk placement comparison

These are individual screens on build `6ad72360c2dbe9b2f65e3cd33d258ce4`. Repeat finalists before changing the default. All serving arms request 1,048,576 shared BF16 tokens and eight sessions, with no explicit session length. Use stock power, adaptive MTP up to three, block verification, coupling on, prefill interleave auto:1, no host KV and a 2048-token prefill batch. Hardware page rounding can give a few extra cache tokens. A session is still limited to the model maximum.

## S, shipped TP3 ownership

The two XTX ranks each own 164 experts per layer and the R9700 owns 184. The native plan reported 1,048,640 cache tokens and 1,048,576 per session. All three ranks reported zero promotions, demotions and staged experts over 1,531 dispatches each. Free memory at startup was 5.84, 5.84 and 2.30 GiB, respectively. KV used 180.62 MiB on each XTX and 10.23 GiB on the R9700. See [the native BF16 comparison of these weights](../2026-12-23-nck22-heat/README.md).

Use `nck18_mtp.run(port, 128, (1, 4, 8))`. Each row gives aggregate wall throughput over six benchmark tasks. Decode step time excludes mixed steps. Cold completion requests use 32,768 and 131,072 input tokens with a one-token reply. Token zero is 629 and each subsequent token is `1000 + (317 * j + length) % 30000`, starting at j = 0. Both reported zero cached tokens and took 11.826 and 49.187 seconds respectively.

| Temperature | Clients | Tokens/s | Decode ms/step | Tokens/step | Accepted |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 187.97 | 11.234 | 2.389 | 46.71% |
| 0 | 4 | 377.32 | 16.493 | 7.856 | 57.76% |
| 0 | 8 | 495.35 | 20.860 | 13.792 | 67.45% |
| 1 | 1 | 210.57 | 11.160 | 2.674 | 59.88% |
| 1 | 4 | 397.58 | 17.135 | 8.659 | 62.97% |
| 1 | 8 | 484.08 | 21.170 | 13.982 | 70.45% |

## Helper admission

The compiled MXFP4 graph selected device rows for widths 1, 4, 16 and 2048 with each architecture's helper libraries. The original card format lists refused an R9700 helper before startup. The trials use the updated archs.yaml in an isolated serving work root. No installed files changed.

The first TP2 sizing run put 6,746 experts on the R9700. The worker served 5,523 routes during startup. Both XTX cards reserved 10.37 GiB of KV apiece. The engine reported 3.59 GiB of host experts per rank and 1,153 and 1,149 promotions. This start establishes the memory cost only. Exclude it from speed comparisons.

At a 29,200 MiB budget, the sealed R9700 assignment matched all 9,160 requested experts. A separate trace recorded only top-10 IDs and batch geometry from benchmark prompts at 1, 4 and 8 clients. Fit each layer with equal offload counts per XTX half, exchanging pairs within each half to reduce the estimated slowest rank's work. Weight batches up to 4, 16 and 32 rows at 30% each and larger batches at 10%. The R9700 received 39.5% of weighted selections on training conversations and 42.3% on the held-out conversations. The live worker served 8,176 routes during startup.

Each XTX had 2,588 trunk experts and 256 draft experts left. The 2,844-slot slab included 32 shadow slots, leaving 32 experts backed by host RAM. Each rank promoted 32 experts (102 MiB) despite 1.08 GiB free. Exclude this start too. Continue the layout comparison at 262,144 shared tokens and size the winning layout separately.

## Fixed comparison pool

The common test pool is now 262,144 tokens over eight sessions. Use the [262K control](s262.json) for every comparison below. The engine reported 262,208 physical tokens and a session limit of 262,144. The activation arena was about 1.14 GiB. The XTX cards each used 180.62 MiB for KV and had 5.84 GiB free. The R9700 used 2.61 GiB for KV and had 9.93 GiB free. Each rank had zero promotions, demotions and staging over 1,562 dispatches. Both prefill requests were cold.

| Layout | T0 tok/s 1 / 4 / 8 | T1 tok/s 1 / 4 / 8 | 32K seconds | 128K seconds |
|---|---|---|---:|---:|
| S | 187.02 / 377.55 / 480.96 | 197.59 / 365.07 / 476.88 | 12.212 | 49.581 |
