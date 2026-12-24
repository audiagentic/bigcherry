# RUM76: a long prompt takes lent KV memory back as it grows

Patch `rad0136_prefill_loan_return` (experiment `prefill-reclaim`) on Radiance 2.13.0, 25 December 2026. All card
runs under the whole-machine `gpu` lease. "Stock" is the 2.13.0 lane build without the patch; "fix" is the same lane
with the experiment.

## Cause

2.13.0 takes the lent KV memory back for the whole of a lone long prompt when it admits it. The call takes back about
twice what the prompt needs, and the loan cannot grow again while a prompt runs, so the lent experts stay off the card
for the whole prefill and are staged again for every chunk. The patch removes that call; the loan is returned as the
prompt grows, as before 2.13.

## Mechanics

The scheduler test `a_lone_long_prompt_takes_no_reclaim_for_the_whole_prompt_at_admission` passes with the patch and
fails with upstream's call put back into the patched source.

## One 256K prompt, `qwen4-tp2-xtx-iq8r` (255,365 tokens)

Order: stock, fix, fix, stock.

| Build | Seconds | Staged per rank |
|---|---|---|
| Stock | 62.99, 63.46 | about 257 GiB |
| Fix | 50.91, 50.95 | about 61 GiB |

## 64K prompt (64,399 tokens) and one client

| Layout | Measure | Stock 2.13.0 | Fix | 2.12.1 |
|---|---|---|---|---|
| `qwen4-tp2-xtx-iq8r` | 64K prompt, s | 13.34, 13.33 | 12.19, 12.28 | 11.95, 12.02 |
| `qwen4-tp2-xtx-iq8r` | staged per card, GiB | 29.7 | 7.07 | 7.06 |
| `qwen4-tp2-xtx-iq8r` | one client, tok/s | 248.0, 249.3 | 254.2 | 254.4, 252.3 |
| `qwen4-r9700-iq4r` | 64K prompt, s | 7.73 | 7.36, 7.37 | 7.28, 7.34 |

## `flashnext-r9700`

| Measure | Stock 2.13.0 | Fix |
|---|---|---|
| 64K prompt, s (three starts each) | 190.38, 187.83, 187.67 | 181.35, 181.71, 181.47 |
| 128K prompt, s (three starts each) | 787.02, 788.32, 787.96 | 710.43, 710.46, 710.35 |
| 8 clients after the prompts, 3 waves, tok/s (two starts) | 91.0, 92.0 | 83.3, 85.7 |
| 8 clients after the prompts, 10 waves, tok/s | 91.0 | 88.6 |
| 8 clients, 10 waves, median ms a step | 197.89 | 196.34 |

Wall time of each wave of 8 requests in the 10-wave runs, seconds:

| Wave | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock | 29.6 | 23.5 | 23.8 | 23.1 | 22.3 | 22.0 | 22.8 | 22.1 | 22.0 | 22.0 |
| Fix | 28.0 | 24.1 | 23.1 | 21.9 | 22.9 | 22.8 | 23.8 | 23.8 | 23.0 | 22.9 |

No run logged a fault or a NaN.

## What stays open

- `flashnext-r9700`, 8 clients after long prompts: the 3-wave runs read about 7 % lower with the fix, mostly in the
  first two waves. Over 10 waves the throughput is 2.6 % lower and the median step time is not higher. A difference of
  a few percent may remain; it was measured once at 10 waves and its cause is not known.
- `qwen4-tp2-xtx-iq8r`, 64K prompt: the fix is still about 2 % slower than 2.12.1 (about 7 ms a 2048-token step). This
  is a second cause, not identified.
- Reply quality was not measured: the patch changes when memory is returned, not what a kernel computes.
