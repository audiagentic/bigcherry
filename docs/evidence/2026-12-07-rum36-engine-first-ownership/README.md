# RUM36: engine-first ownership and the heat orientation (2026-12-07)

Qwen4 (IQ8R, DFlash2, two 7900 XTX ranks with the R9700 as the one head helper) and Flash-Next (R9700 engine, two XTX
head helpers, 6900 XT tail). One fresh start per arm, stock installed release, temperature 0, one session per table.
Seeds: the shipped heat files are `max - count` ("hot-first", smallest value = hottest); the cold-first seeds are
`max - value` of those files (raw-count order).

## The heat file forms (card-free reading)

| input | form | consumer |
|---|---|---|
| live histogram written by the engine (`R3_MOE_WORKER_HISTOGRAM`, `--record-heat`) | raw route counts, `uint32[128][experts]` | tools, drift check |
| shipped seed (`qwen4.hot-first`, `flashnext-mixed.hot-first`) | `max - count`, hottest = smallest | `experts.cpp` heat reader, balance block |
| `experts.cpp` heat reader | sorts the file ascending, stable; a helper takes the smallest values first | owner selection |

The comment and the log text in `experts.cpp` ("coldest first, so the engine keeps the experts most tokens route to")
describe a raw-count file. With the shipped hot-first seeds the helper takes the **hottest** experts first and the
engine keeps the coldest. The balance block and the heat tools (`heat-invert`, `heat-drift`, `balance_score`) already
assume the `max - count` form. The text must be fixed together with the rule.

Correlation of the Qwen4 seed with live counts: -0.84 (value 0 sits on the hottest expert, 7111 on never-routed ones).

## Qwen4: heat orientation by helper budget

Local route share is the share of live routes whose expert stays on the engine ranks (computed from the live histogram
and the owner order; the real q4bmin owner map was checked: 336 helper experts carry 30.4% of routes).

| helper budget (owned) | seed | local route share | 1 stream tok/s (engine) | ms/step | 6 streams tok/s | 7k / 28k prefill s |
|---|---|---|---|---|---|---|
| derived (9838) | hot-first | 0.002 | 87.5 (96.4) | n/a | 243.3 | 1.88 / 5.72 |
| derived (9838) | cold-first | 0.337 | 91.7 (100.8) | 33.6 | 254.0 | 1.86 / 5.59 |
| 20000 MiB (6564) | hot-first | 0.040 | 87.0 (96.0) | n/a | 271.0 | 1.88 / 5.74 |
| 12000 MiB (3938) | hot-first | 0.141 | 100.0 (111.3) | 30.3 | 284.7 | 1.88 / 5.73 |
| 12000 MiB (3938) | cold-first | 0.957 | 110.6 (123.2) | 27.0 | 309.3 | 1.59 / 5.00 |
| 1024 MiB (336) | hot-first | 0.696 | 120.2 (135.1) | 23.5 | 316.8 | 1.79 / 5.45 |
| 1024 MiB (336) | cold-first | 0.999 | **166.7 (191.8)** | **19.9** | **374.5** | **1.46 / 4.52** |

KV is the same in every arm (7.18 GB, 1,048,724 tokens). Cold-first at the 1024 floor is 1.39x the hot-first floor,
1.9x the derived control and 2.6x the invalid 64.3 tok/s reference.

KLD against the stock reference (8,240 positions, one sequence, no speculation):

| arm | mean | median | p99 | max | top-1 | non-finite | KLD > 1 |
|---|---|---|---|---|---|---|---|
| 1024 floor, hot-first | 0.01852 | 0.00604 | 0.150 | 1.28 | 0.9336 | 0 | 2 |
| 1024 floor, cold-first | 0.01894 | 0.00613 | 0.161 | 1.74 | 0.9342 | 0 | 3 |
| control against itself | 1.4e-7 | 0 | 0 | 0 | 1.0000 | 0 | 0 |

The drift is what moving experts between kernels costs (as in the libr3d note) and is the same size in both
orientations.

## Flash-Next: cold-first is worse

| arm | 1 stream tok/s | 6 streams tok/s | 7k / 28k prefill s |
|---|---|---|---|
| fn0, shipped hot-first | 111.7 | 245.1 | 2.67 / 7.85 |
| fn0cf, cold-first | 95.3 | 196.0 | 3.22 / 9.55 |

The Flash-Next layout has a slow RDNA2 tail: hot-first gives the tail the coldest experts by design (the heat-drift
tool: "the heads own the hottest, the tail the coldest"). Inverting the file gives the tail the hottest and it paces
the collective (-15% decode). The Flash-Next seed stays as shipped.

## Rule that follows (RUM36 step 3)

- The engine reservation takes the hottest experts its ranks admit, first.
- The helpers split the remainder: head helpers take the hotter remainder, a slow tail the coldest.
- One heat form (`max - count`) read in one place; the comment and log text in `experts.cpp` say what it does.
- No hand-set budget: `budget-mib` 1024 with a cold-first seed works today as an operator knob and is not shipped.
