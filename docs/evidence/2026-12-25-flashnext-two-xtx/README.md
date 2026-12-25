# RSC56: Flash-Next on two RX 7900 XTX with helpers, baseline and first decode tuning

Date: 2026-12-24 (UTC). Radiance 2.12.1, commit `642ea665d`, stock power. `tp2xtx` is the pair with the R9700 and the
RX 6900 XT as expert helpers, `tp2xtx-r9700` the pair with the R9700 only. All runs used one build. Raw runs and
scripts are in `<work-root>/runs/rsc56` and `<work-root>/runs/rsc56-lanes`.

Load: `bigcherry.bench.stream_bench`, 256 prompt and 256 output tokens, 3 repetitions, seed 11; `words` are generated
prompts, `code` is text from this repository. The figure is milliseconds a decode step (lower is better).

## Baseline

Order: 4gpu, tp2xtx, r9700, r9700, tp2xtx, 4gpu; one start each. Means of the two starts.

| Arm | code 1 | code 4 | code 8 | words 1 | words 4 | words 8 |
|---|---:|---:|---:|---:|---:|---:|
| `flashnext-4gpu` | 19.4 | 49.6 | 68.4 | 19.4 | 44.1 | 55.5 |
| `flashnext-tp2xtx` | 20.4 | 49.7 | 61.5 | 21.3 | 45.8 | 54.8 |
| `flashnext-tp2xtx-r9700` | 19.7 | 48.8 | 58.8 | 20.0 | 45.2 | 52.9 |

Cold prompt, tokens a second, both starts:

| Arm | 32K | 128K |
|---|---:|---:|
| `flashnext-4gpu` | 3,543, 3,568 | 3,525, 3,536 |
| `flashnext-tp2xtx` | 2,757, 2,821 | 2,691, 2,703 |
| `flashnext-tp2xtx-r9700` | 2,750, 2,738 | 2,559, 2,507 |

## Pre-queued lane for 32 rows, and the pair's own heat file

| Arm | code 1 | code 4 | code 8 | words 1 | words 4 | words 8 |
|---|---:|---:|---:|---:|---:|---:|
| `tp2xtx`, 32-row lane (2 runs) | 21.1 | 32.1 | 40.4 | 22.7 | 32.2 | 41.2 |
| `flashnext-4gpu`, 32-row lane (1 run) | 20.4 | 31.1 | 43.8 | 21.0 | 29.0 | 42.5 |
| `tp2xtx`, own heat file (1 run) | 20.1 | 51.4 | 58.5 | 20.4 | 47.4 | 56.3 |

The 32-row lane takes four and eight clients to the fast hand-off and costs one client 3 to 8 %. Cold prompts did not
change. The helper logs show the lane in use. Replies cannot be compared as text: two starts of the same settings give
different greedy replies. A heat file recorded on the layout itself gave no clear gain.

## Lane lists on `flashnext-4gpu`

Lists were set with a host `helper_profile.yaml`. Forward then back; means of two starts except where noted.

| Lanes | words 1 | 2 | 4 | 8 | code 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 rows (today) | 19.4 | 43.2 | 45.1 | 56.7 | 19.4 | 41.0 | 48.4 | 68.4 |
| 32 rows | 20.9 | 23.9 | 29.1 | 42.9 | 20.4 | 23.6 | 31.1 | 44.0 |
| 4 and 32 rows | 20.0 | 23.6 | 28.9 | 42.4 | 19.6 | 23.4 | 31.0 | 43.9 |
| 4, 8, 16 and 32 rows (1 start) | 20.2 | 23.1 | 29.1 | 42.5 | 19.7 | 23.8 | 31.6 | 44.5 |

The second start with four lanes **hung the GPU on its first request** (`mailbox_add_rows_kernel`; the engine exited
after 60 s; the helpers had served no small request). Tracked as RSC57. No further four-lane starts were made.

### Where one client loses time with two lanes

Traced one-client starts, `trace-today` (lane of 4 rows) and `trace-lanes2` (4 and 32 rows), requests of more than 4
rows: the helper's kernel time and the delay until it starts did not grow. The delay is an upper bound (engine time
from publish to done, less the helper's own time). Requests of 4 rows or fewer do take longer on the card with the
second lane armed (the reviewer's split of the same traces, `lane_split.py`), median microseconds:

| Helper | 1 row | 2 to 4 rows |
|---|---|---|
| RX 6900 XT | 58 to 102 | 64 to 110 |
| RX 7900 XTX | 40 to 60 | 88 to 92 |

That is about 0.2 ms a step, of the 0.2 to 0.4 measured. The next step is to queue work ahead in one lane only (RSC56
section 15, step B), which needs code.

## Not done

- A 16-row lane alone: no result (one start was refused for 1.4 MiB of free memory on the RX 6900 XT, the planner does
  not count the lanes' programs; a second was refused because inputs changed during measurement).
- The 16/8 cache on `tp2xtx` does not start: 52 device bands have no kernel.
