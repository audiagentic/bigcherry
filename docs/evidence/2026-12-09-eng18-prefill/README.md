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

## Where the drafting cost goes (canary, same day)

**The drafter's context pass is not most of it, so skipping rows outside the 2,048-token window is not worth building.**

One `--profile-ops` launch each of A and D with one 44K prompt: all kernels declared with the drafter, context pass
included, total about 0.29 s on each gfx1100 rank and 0.18 s on the gfx1201 rank over the whole launch (warm-ups
included). Profiling adds synchronisations, so this is kernel time, not a wall-clock share.

Then one unprofiled launch each, four cold 44K prompts, with arm E = A with `checkpoint-draft-window: false`:

| Arm | Setting | Median s | Each prompt, s |
| --- | --- | ---: | --- |
| A | 3 draft tokens (shipped) | 19.16 | 18.13, 19.11, 19.20, 19.27 |
| E | A without checkpoint-draft-window | 18.06 | 18.61, 18.08, 18.02, 18.05 |
| D | drafting off | 17.62 | 17.66, 17.62, 17.61, 17.62 |

- E is 0.45 s above D: that is the most that everything else about drafting, the context pass included, adds.
- A is above E by about 1.1 s here, and by about 0.6 s against the earlier A launch (18.71 s). So A moves between
  launches, and the size of this part is not settled. It points at saving the drafter's window with each checkpoint
  (11 saves for this prompt).
- Upper bound for skipping context rows: checkpoints are 4,096 tokens apart and each needs its 2,048-row window, so at
  most about half the rows could be skipped, which is at most about 0.2 s of 18 s.
- `checkpoint-draft-window` stays on: it takes about 1.5 s off the first token of a small turn on a long session
  (`docs/evidence/2026-11-29-rsc21-draft-window-long`).

## Untested lead

With the drafter's window in the snapshot, `Engine` does the whole checkpoint save, trunk state included, behind the
drafter's context pass instead of right after the step (`core/engine.cpp`, `save_checkpoints`). Saving the trunk state
at its usual point and only the drafter's window after the context pass might recover the A-to-E part. Not measured.
