# RSC21: checkpoint-draft-window at long context, beside other requests, and with eight sessions

Date 2026-11-29, bc-radiance 2030.12.0, `qwen27b-tp3-long-q8` copy as in `../2026-11-29-rsc21-draft-window`
(524288, `bf16_i8`, three cards, stock power). A = shipped settings, B = `checkpoint-draft-window: true`; no other
difference. Each of three tests ran A, B, B, A, one server and one GPU lease per run. All 12 runs ended cleanly with
power settings unchanged. Pairs below are the two runs of an arm. Scripts are beside this file; numbers: `summary.json`.

## 1. Small turns on a conversation from 262K to 327K tokens (80 turns, median 708 new tokens a turn)

| | A | B |
|---|---|---|
| tokens computed a turn, median | 2,601 / 2,604 | 891 / 893 |
| time to first token, median | 2.95 / 2.96 s | 1.42 / 1.42 s |
| time to first token, 90th percentile | 3.82 / 3.82 s | 2.05 / 2.09 s |
| 79 turns, total | 339 / 346 s | 212 / 213 s |
| draft refills | 71 / 70 | 0 / 0 |
| decode tokens/s, median | 102.2 / 98.6 | 100.8 / 100.8 |

No turn in any run re-read more than half of the earlier conversation. The first, cold 262K prompt took 161.6 to
162.8 s in all four runs.

## 2. Speed checks

Cold prompts (cache reset before each). The labels in `perf.py` are approximate; these are the server's token counts.

| prompt tokens | A, first text | B, first text |
|---|---|---|
| 30,287 | 12.66 / 12.76 s | 12.74 / 12.70 s |
| 34,958 | 14.93 / 14.83 s | 14.80 / 14.75 s |
| 150,474 | 78.8 / 78.9 s | 78.8 / 78.9 s |
| 150,790 | 79.0 / 79.0 s | 78.8 / 79.0 s |
| 305,301 | 200.4 / 200.8 s | 200.6 / 200.7 s |
| 407,508 | 303.9 / 304.2 s | 304.1 / 304.2 s |

Decode with nothing beside it, 1,500 tokens: about 180 and 175 tokens/s after two 4K prompts and 110 after a 133K prompt,
every run of both arms within 0.1%, with the same draft acceptance.

Beside each other: three 1,500-token decodes, a cold 64K prompt sent after 3 s, and a fourth conversation taking 12
small turns. Two rounds, with different text.

| round 1 / round 2 | A (two runs) | B (two runs) |
|---|---|---|
| decode tokens/s per stream | 22.3, 22.7 / 19.5, 19.4 | 28.9, 29.1 / 23.9, 23.9 |
| cold 64K, first token | 46.3, 45.3 / 58.8, 58.5 s | 40.4, 40.1 / 51.8, 51.9 s |
| small turn first token, median | 2.07, 2.09 / 1.72, 1.72 s | 0.85, 0.86 / 0.86, 0.86 s |
| whole round | 81.5, 80.6 / 88.1, 88.1 s | 52.6, 51.9 / 63.7, 63.8 s |
| longest pause in a decoding stream | 1.28, 1.29 / 1.41, 1.41 s | 1.37, 1.31 / 1.39, 1.38 s |

The longest pause did not improve; in one round one B run was 0.08 s longer than both A runs.

## 3. Eight sessions at once, 50 turns each, small turns, to about 67K tokens each

| | A | B |
|---|---|---|
| whole run (400 requests) | 750 / 751 s | 389 / 378 s |
| tokens computed a turn, median | 2,571 / 2,577 | 926 / 926 |
| time to first token, median | 3.76 / 3.70 s | 1.28 / 1.28 s |
| time to first token, 90th percentile | 5.98 / 5.96 s | 2.43 / 2.72 s |
| draft refills | 373 / 374 | 0 / 0 |
| turns that re-read more than half | 0 / 0 | 0 / 0 |

## Checkpoint slots

Both arms have 80 slots and the same KV capacity (938,960 tokens). The flag makes a slot 61.15 MiB a rank instead of
56.11, about 1.18 GiB more pinned host memory over three ranks. With eight sessions, slots were reclaimed by the
retention rule in both arms (307 and 331 times in A, 339 and 333 in B); none was lost to a full store and none was
refused. In the speed checks, 31 (A) and 28 (B) were lost to a full store. No preemptions, no failed window seeds and no
stale windows in any run.

## Limits

- Two runs an arm. Synthetic prompts and greedy decoding through `/v1/completions`, not a recorded client session.
- This does not test output equality; see `../2026-11-29-rsc21-resume-exactness` (resumed and cold replies differ with
  or without the flag).
- The shipped config is unchanged. Turning the flag on is the owner's decision.
