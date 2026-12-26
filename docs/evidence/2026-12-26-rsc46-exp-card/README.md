# RSC46: packed 16/8 rows from libr3d-exp on two RX 7900 XTX (Flash-Next)

Card run of #3798, 2026-12-26, approved by the owner. Build `a75347076db8e6f5e0c0718c391eb5b9` (head of the branch). Its `libr3d-exp.so` has the
same kernel code as the reviewed build `0173656d9ded0e8bb99fc462d1b794c9` (2,726 symbols, none changed, added or removed).

**Result: correct, and slower when serving. It does not ship.** The replayed-route quality run was not started, as the
speed step failed.

## Kernels alone ([kernel-results.txt](kernel-results.txt))

Store check, exact inputs against INT8, references and both mutants (key offset, scale group) pass
(`compare.py` of [2026-12-25-rsc46-flash-xtx](../2026-12-25-rsc46-flash-xtx/README.md), with its cases pointed at
`libr3d-exp`). Time against INT8: decode 7 to 21 % slower with one query row, 9 to 16 % faster with five rows from 64K
tokens; prefill 1 to 2 % slower.

## Served (`flashnext-tp2xtx` 8/8 against `flashnext-tp2xtx-bf16i8`, one build, one test home)

Helpers: R9700 and RX 6900 XT. 181 GiB of host memory free at each speed start.

| | 8/8 | 16/8 |
|---|---:|---:|
| Cache, KiB a token | 7.36 | 10.77 |
| Cache a card | 4.54 GiB | 6.25 GiB |
| Experts on each XTX | 12.32 GiB | 11.01 GiB |

Selected rows (the served graph): `attn_decode`, `attn_decode_gq`, `attn_prefill`, `kv_store` and
`qk_norm_rope_gate_kv_store`, all `b16i8_bc` from `libr3d-exp`; no INT8 trunk row. The profile table shows calls for the
ops of all but the plain `kv_store`, which **did not run**. No hardware kernel trace was taken; one is still owed before
any promotion.

Known answers: eight plain completions; stock answers seven, and the packed layout gives the same text for all eight.
(A first set of three was no guard: stock missed two of them.)

One long reply differs: to the cold 39.7K-token prompt of random words, `a1`, `b1` and `a2` answered ` harbor` and `b2`
answered ` fj`. It may be a near tie on a prompt without a right answer. All known answers above are under 20 tokens, so
correctness on long prompts is not shown by this run.

A B B A, 8/8 first (`a1.jsonl`, `b1.jsonl`, `b2.jsonl`, `a2.jsonl`):

| | 8/8 | 16/8 | |
|---|---:|---:|---|
| Cold prompt of 39,701 tokens, s | 16.10, 16.13 | 17.43, 17.86 | 9 % slower |
| 192 output tokens, s | 1.58, 1.60 | 1.68, 1.70 | 6 % slower |
| 8 clients, ms/step (mean of 3) | 65.7, 65.2 | 67.2, 68.1 | 3 % slower |
| 4 clients, ms/step | 53.8, 52.8 | 53.7, 53.6 | level, rounds vary 46 to 58 |
| 1 client, ms/step | 20.80, 21.16 | 21.49, 21.12 | level |

Drafts a step are about equal (8 clients: 21.0, 20.3 against 20.1, 20.6).

The likely cause of the loss, not isolated by a run of its own: the larger cache leaves room for 1.3 GiB fewer experts
on each XTX, so more work goes to the helpers.

## Planted keys on the long prompt

A further 16/8 and 8/8 start: a raw prompt of 40,068 tokens with five keys planted in it, asked six times (alone, again,
and four at once). Replies were limited to 64 tokens and were cut off at the third key. The two keys each reply had room
for (ALPHA, BRAVO) are right on all six asks in both arms; the other three were not tested. No ask reused cached tokens
(`cached_tokens` 0). No errors.

## Limits

One model and one layout, two starts an arm. No KLD. No Qwen4 run. Scripts and server logs are in the run folder, not
here.
