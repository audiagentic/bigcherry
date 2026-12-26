# RSC46: packed 16/8 rows from libr3d-exp on two RX 7900 XTX (Flash-Next)

Card run of #3798, 2026-12-26, approved by the owner. Build `a75347076db8e6f5e0c0718c391eb5b9` (head of the branch). Its `libr3d-exp.so` has the
same kernel code as the reviewed build `0173656d9ded0e8bb99fc462d1b794c9` (2,726 symbols, none changed, added or removed).

**Result: correct. At its own settings it serves slower than 8/8, because the larger cache takes room from the experts;
at equal experts no loss is shown ([below](#equal-experts-on-each-xtx)).** The rows stay experimental and no layout uses
them. The replayed-route quality run was not started.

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

## Equal experts on each XTX

The first comparison gave 16/8 fewer experts (the larger cache took 1.3 GiB on each XTX). Here 8/8 gets the same cache
bytes (`kv-cache-tokens: 767195`), so both arms hold 11.01 GiB of experts on each XTX. A B B A, same build and home,
no faults, no errors.

| | 8/8 | 16/8 |
|---|---:|---:|
| Cold prompt of 39,701 tokens, s | 18.00, 19.02 | 17.76, 17.44 |
| 192 output tokens, s | 1.72, 1.72 | 1.70, 1.68 |
| 8 clients, ms/step (mean of 3) | 67.0, 62.7 | 67.4, 68.4 |
| 8 clients, drafted tokens/s | 303, 297 | 302, 303 |
| 4 clients, ms/step | 52.9, 54.5 | 52.4, 52.8 |
| 1 client, ms/step | 21.24, 21.64 | 21.48, 21.11 |

At equal experts 16/8 shows no speed loss: 8/8 loses its lead when it loses the experts (cold prompt 16.1 s with its own
cache size, 18.0 and 19.0 s here). The 8-client step reads 4.7 % longer for 16/8, inside the 7 % between the two 8/8
starts, with the same drafted tokens a second. So the loss above comes from the room the cache takes, not from the rows.
As shipped, 16/8 still pays that room.

Keys, chat endpoint, thinking off, 256 reply tokens: all five found on all six asks in all four starts (30 of 30 each),
no cached tokens.

### `Two plus two equals`: a near tie

To the raw prompt `Two plus two equals`, the 8/8 starts with the enlarged cache first continued ` five.`; 8/8 with its own
cache size and the 16/8 starts continued ` four.`. A further test (one build and home, 40 raw prompts with their 20 best
tokens' log probabilities, twice, then chat) reads it, by rules set before the run, as a near tie that a change of
rounding flips. Gap = log probability of ` four` minus the best other token:

| start | cache tokens | experts on the helpers | reply | gap, nats |
|---|---:|---|---|---:|
| L1 | 524,288 | 11,706 + 2,966 | ` four` | +0.100 |
| L2, and L4 (its repeat) | 767,195 | 11,729 + 4,048 | ` five` | -0.158 |
| L3 | 650,000 | 11,722 + 3,518 | ` five` | -0.116 |
| P, production `flashnext-4gpu` | its own | 8,987 + 9,050 + 1,354 | ` four` | +0.008 |

- The change from L1 to L2 (0.26) is smaller than the largest change of the other 39 prompts from L1 to L3 (0.80).
- L2 and L4 agree on every gap and every chat reply. Chat replies are equally right in all five starts.
- One other raw prompt is as close (`The chemical symbol for gold is`, gaps within 0.1).
- **A shipped layout can show the same flip**: `flashnext-4gpu` answers ` four` by 0.008.
- L3 and P do not repeat exactly between their two passes (largest gap difference 0.46 and 0.17); L1, L2 and L4 do.

The test does not separate the cache size from the placement that follows from it; the reading did not call for that.

## Limits

One model and one layout, two starts an arm. No KLD. No Qwen4 run. Scripts and server logs are in the run folder, not
here.
