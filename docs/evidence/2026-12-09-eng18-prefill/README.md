# ENG18: does 7 draft tokens slow 27B prefill? (2026-12-09)

## Result

**No.** Cold-prompt time to first token is the same with 3 and with 7 draft tokens at about 2K, 16K and 44K prompt
tokens. The 17.8-18.2 s against 18.3-18.5 s that stage 1 saw at 43,752 tokens (one request a launch) did not repeat. No
setting or code change is needed, and no per-op profile was taken.

Turning drafting off does make long prefill faster (arm D): about 0.45 s at 16K and 1.0 s at 44K (5-7%). The depth
of the draft block does not change that cost.

## Time to first token, seconds: median (range) of four cold prompts

| Arm | Draft tokens | 2K | 16K | 44K |
| --- | --- | ---: | ---: | ---: |
| A | 3 draft tokens (shipped) | 0.81 (0.77-0.82) | 6.50 (6.39-6.52) | 18.71 (18.54-18.90) |
| B | 7, draft-short-from 2 | 0.80 (0.73-0.81) | 6.46 (6.42-6.49) | 18.67 (18.50-18.80) |
| C | 7 | 0.78 (0.75-0.80) | 6.46 (6.42-6.47) | 18.63 (18.55-18.64) |
| D | 0 (drafting off) | 0.74 (0.73-0.79) | 6.03 (6.00-6.37) | 17.68 (17.57-17.93) |

## Method

- Installed release `bc-radiance-2060.8.2`, read only; config `qwen27b-tp3-long-q8` with only the port and the draft
  settings changed. Launched with `bc-serve serve`, default `stock` power profile (no card settings written), one `gpu`
  lease a launch.
- One launch an arm, in the order A, B, C, D. Each launch: one discarded warm-up at each length, then four rounds of
  2K, 16K, 44K. Every prompt starts with its own text, and every request reported 0 cached tokens. All arms got the same
  prompts and returned the same first eight tokens for each.
- Per-request values are in `measurements.json`.

## Limits

- The planned mirrored second half (D, C, B, A) was not run: the first half showed no difference between A and B or C.
  So the spread between two launches of the same arm was not measured. Within one launch the 44K range is about 0.4 s,
  and a difference smaller than that cannot be ruled out.
- Prefill step time from the `/metrics` counters is not reported: on the shorter prompts the counters did not line up
  with request boundaries.
- Arm D rests on one launch. Its 44K range does not overlap any drafting arm's.

## Follow-up lead, not tested

The drafter's context pass runs on every prefill row (`Scheduler::block_begin` copies each trunk entry's row count),
while the DFlash2 attention window is 2,048 tokens. The D result is the upper bound on what skipping unread rows could
save. With `checkpoint-draft-window` on, the rows before each saved checkpoint are still needed, so the real saving
would be smaller.
