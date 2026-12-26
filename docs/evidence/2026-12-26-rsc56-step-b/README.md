# RSC56 step B: two small lanes on flashnext-4gpu, the lane in use queued ahead

Card run by bigcherry-4, 2026-12-26. Order A B B A: A = `main` 451cd8b50 with its one small lane, B = `5117a47af` with
`small_lanes: [4, 32]` in the run's work root. Production `flashnext-4gpu` file; 256-token replies, three rounds a load.
No faults, no stalls, replies the same in every start, both lanes in B's helper logs.

| clients | text | A ms/step | B ms/step | | gap with all active, A / B ms |
|---:|---|---:|---:|---:|---|
| 1 | code | 19.48 | 19.46 | -0.1 % | 19.48 / 19.43 (-0.2 %) |
| 1 | words | 19.26 | 19.21 | -0.2 % | 19.20 / 19.19 (-0.0 %) |
| 2 | code | 40.38 | 24.38 | -39.6 % | 46.66 / 24.73 (-47.0 %) |
| 2 | words | 43.24 | 23.32 | -46.1 % | 49.14 / 24.95 (-49.2 %) |
| 4 | code | 48.26 | 29.19 | -39.5 % | 53.67 / 32.63 (-39.2 %) |
| 4 | words | 44.11 | 28.86 | -34.6 % | 52.97 / 31.76 (-40.0 %) |
| 8 | code | 65.72 | 43.43 | -33.9 % | 78.79 / 51.29 (-34.9 %) |
| 8 | words | 55.33 | 42.27 | -23.6 % | 66.85 / 49.66 (-25.7 %) |

Limits set before the run: one client at most 1.5 % slower; four and eight clients at least 15 % less time a step. Pass.

**Epoch cycle** (one start of B, `observe` with `epoch_cycle_s: 2`, 1 and 8 clients): 24 cycles completed, pre-queueing on,
replies the same, no stall. Each same-map commit calls `retarget_bank`. The only refused pre-queue lines are from a
measuring helper with no experts in the first round, which A shows too.

**Not run**, both listed in RSC56's card section, and needed before a layout states a second lane: twelve fresh starts
with a first request each and two idle waits of 60 s; one 32K prompt during the decode of three clients. A live expert
move cannot meet these lanes (pre-queueing is off under a placement policy or forced moves).
