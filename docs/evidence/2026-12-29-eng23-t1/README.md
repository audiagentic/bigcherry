# ENG23 T1: idle gaps on the engine card inside a model pass (29 December 2026)

Question (owner): would multiple queues, or queuing the next expert kernels ahead, win anything on the engine card?

**Answer: no, for the passes the trace sees; Flash-Next at eight clients is still open.** Gaps where the queue may have
run dry (a host operation lies between two dispatches) are 0 % on Qwen4 and 1.8 % of a model pass on Flash-Next at one
client, under the design's 2 % stop line.

**Only passes played from a recording are stamped.** A pass the host issues live (a new shape, or the check before its
first play) is neither stamped nor counted.

## Setup

Lab builds of main (`--dispatch-stamps 32`: card 0, one pass in 32), power profile stock, a fresh work root and fresh
plan, decode-only load: one client for 800 tokens, then eight for 400. Flash-Next: `flashnext-4gpu`, main at
826b47eec. Qwen4: `qwen4-tp2-xtx-iq8r`, main of the morning of 29 December (before 81488b7e5). Gaps are split by
`tools/lab/radiance/stamp_gap_kinds.py`. Stamping costs throughput, so no step time here is a speed.

Raw stamps, layouts and scripts: `<work-root>/artifacts/ENG23-t1/`.

## Main model pass

| Layout, clients | Passes | Pass wall, ms | Between plays | Barriers before ordered dispatches |
|---|---|---|---|---|
| Qwen4 TP2, 1 | 12 | 9.0 | 0 (one play) | 0.06 ms, 0.6 % |
| Qwen4 TP2, 8 | 5 | 23.4 | 0 (one play) | 2.14 ms, 9.1 % |
| Flash-Next, 1 | 10 | 18.3 | 0.33 ms, 1.8 % | 1.49 ms, 8.1 % |
| Flash-Next, 8 | 1 | 29.4 | 0.34 ms, 1.2 % | 1.50 ms, 5.1 % |

Every stamped pass used one queue.

- Flash-Next's pass has 144 plays, three a layer. Its between-play gaps are two kinds of boundary, each about 3.6 µs a
  layer: the size of an ordinary barrier gap inside a play, so queuing ahead would probably recover nothing even there.
- The wait for the helpers is not a gap: it is busy time in a polling kernel (ENG21).

## Limits

- **Flash-Next at eight clients is open.** One model pass was stamped where one in four of the stamped passes was
  expected. From the pass counts (inference, not a direct reading), about 150 of its 181 model passes were not played
  from a recording, so its row says nothing about most steps.
- Time between passes is not in the trace. At eight clients the stamped run's mean step was 52 ms against a 29 ms model
  pass; this trace does not say what fills the rest (other passes of the step, or host work).
