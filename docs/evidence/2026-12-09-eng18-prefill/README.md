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

## Where the drafting cost goes

**Saving the drafter's window at checkpoints costs nothing measurable. What does cost the drafting arms their time is
not identified.** Arm E = A with `checkpoint-draft-window: false`.

Mirrored run, four cold 44K prompts a launch:

| Order | Arm | Median s | Each prompt, s |
| ---: | --- | ---: | --- |
| 1 | A | 19.16 | 19.21, 19.12, 19.08, 19.25 |
| 2 | E | 19.18 | 19.28, 19.09, 19.16, 19.20 |
| 3 | E | 19.14 | 19.15, 19.14, 19.26, 19.13 |
| 4 | A | 19.09 | 19.03, 19.21, 19.01, 19.16 |

- A and E are the same. The checkpoint save waiting behind the drafter's context pass is not worth changing.
- An earlier single launch each (E 18.07 s, A 19.16 s) had suggested about 1 s for that save. It did not repeat; the
  reading taken from it (that the rest of drafting adds at most 0.45 s) is withdrawn.
- A drafting launch's 44K time has ranged from 18.07 to 19.17 s across sessions, more than the spread inside one
  launch, so single-launch comparisons of drafting arms here are not reliable. Drafting off gave 17.68 and 17.62 s in
  its two launches, 1.0 to 1.5 s below the drafting launches run next to it.
- In a `--profile-ops` launch the kernels declared with the drafter, context pass included, total about 0.29 s on each
  gfx1100 rank and 0.18 s on the gfx1201 rank, warm-ups included. That is far less than the wall-clock gap to drafting
  off. Profiling adds synchronisations, so it does not show where the rest is.
- Skipping context rows outside the 2,048-token window would, with checkpoints 4,096 apart, skip at most about half
  the rows. By kernel time that is about 0.15 s. Whether it would also remove part of the unexplained time is not known,
  so it has not been built.
