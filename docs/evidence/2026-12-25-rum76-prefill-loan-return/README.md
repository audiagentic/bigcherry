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

## Comparison with 2.12.1: `flashnext-r9700`, 8 clients after long prompts

Order: 2.12.1, stock 2.13.0, fix, 2.12.1; 10 waves each. The criterion, set before the run: waves 6-10 of the fix no
slower than 2.12.1 beyond the spread of its two runs.

| Measure | 2.12.1 (two starts) | Stock 2.13.0 | Fix |
|---|---|---|---|
| 8 clients, waves 6-10, tok/s | 74.9, 74.5 | 90.6 | 91.0 |
| 64K prompt, s | 206.64, 206.42 | 187.50 | 181.35 |
| 128K prompt, s | 798.63, 798.75 | 787.53 | 710.16 |
| One client, tok/s | 43.1, 43.0 | 42.8 | 43.0 |

Wall time of each wave, seconds:

| Wave | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.12.1 | 33.1 | 28.1 | 27.8 | 27.5 | 27.5 | 28.2 | 27.2 | 26.5 | 27.3 | 27.5 |
| Stock 2.13.0 | 28.8 | 24.3 | 23.2 | 23.0 | 23.9 | 23.1 | 22.3 | 22.0 | 22.0 | 23.7 |
| Fix | 28.0 | 22.4 | 22.5 | 23.9 | 23.9 | 22.4 | 21.9 | 22.7 | 22.0 | 23.5 |
| 2.12.1 | 34.0 | 27.5 | 27.6 | 27.4 | 27.7 | 28.4 | 27.1 | 27.5 | 27.7 | 26.8 |

The fix passes. In this pair it is level with stock 2.13.0; in the earlier 10-wave pair above it read 88.0 tok/s
against 92.4 in waves 6-10, about 5 % lower. Both are reported: a loss of up to 5 % against stock 2.13.0 in this
workload is not ruled out, and 2.13.0 with or without the patch is faster here than 2.12.1.

Both 10-wave pairs against stock 2.13.0, waves 6-10, tok/s:

| Pair | Stock 2.13.0 | Fix |
|---|---|---|
| First (stock, fix) | 92.4 | 88.0 |
| Second (2.12.1, stock, fix, 2.12.1) | 90.6 | 91.0 |

The difference changes sign between the pairs, so a loss of up to 5 % against stock cannot be excluded.

## `qwen4-r9700-iq4r`, 8 clients, 20 waves

Order: 2.12.1, fix, fix, 2.12.1.

| Measure | 2.12.1 | Fix |
|---|---|---|
| Waves 6-20, tok/s | 913.2, 917.0 | 919.5, 919.5 |
| 64K prompt, s | 7.35, 7.34 | 7.36, 7.37 |

All four 20-wave runs, in run order, wall time of each wave in seconds:

| Build | Waves 1-20 | Waves 6-20, tok/s |
|---|---|---|
| 2.12.1 | 2.3 2.2 2.2 2.3 2.2 2.4 2.4 2.1 2.2 2.2 2.2 2.2 2.4 2.2 2.1 2.2 2.1 2.2 2.3 2.3 | 913.2 |
| Fix | 2.2 2.4 2.3 2.2 2.1 2.3 2.2 2.2 2.3 2.3 2.2 2.3 2.2 2.1 2.3 2.3 2.1 2.2 2.2 2.2 | 919.5 |
| Fix | 2.4 2.2 2.2 2.3 2.2 2.3 2.2 2.3 2.1 2.2 2.2 2.2 2.2 2.4 2.1 2.3 2.2 2.2 2.2 2.3 | 919.5 |
| 2.12.1 | 2.3 2.1 2.4 2.3 2.3 2.2 2.2 2.2 2.1 2.4 2.2 2.2 2.3 2.2 2.2 2.4 2.3 2.2 2.1 2.2 | 917.0 |

## What stays open

- `flashnext-r9700`, 8 clients after long prompts, against stock 2.13.0: the two 10-wave pairs read about 5 % lower
  and level. Whether a small difference remains, and its cause, are not known.
- `qwen4-tp2-xtx-iq8r`, 64K prompt: the fix is still about 2 % slower than 2.12.1 (about 7 ms a 2048-token step). This
  is a second cause, not identified.
- Reply quality was not measured: the patch changes when memory is returned, not what a kernel computes.
