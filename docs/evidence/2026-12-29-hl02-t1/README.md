# HL02 T1: CPU push against GPU pull in the two-shot's own pattern (29 December 2026, AEDT)

**Result: a push saves nothing on the three-card exchange and costs 16 to 18 % on the two-card one. The stop line of the
design (0.3 ms a layer or 10 % of the call) is not reached.** Lab transfer test, not an engine or model measurement.

## Setup

- `tools/lab/radiance/hl02-host-attributes/twoshot_push.hip`, built with ROCm 7.2.4 `hipcc -O2 -mavx2` for gfx1100 and
  gfx1201. Cards: two RX 7900 XTX (PCIe Gen4 x8 each) and an R9700 (Gen4 x4). Leases on the three cards and an
  exclusive build lease (quiet host). Two-card runs used the two XTX.
- The first card was checked first (`run_matrix.py`): while it reads host memory, the other XTX falls from 13.4 to
  6.75 GB/s and the R9700 from 6.74 to 3.39. It is the card pushed to.
- Shares 64,64,0 (current per the engine logs of 28 December), 4 blocks, 4 pieces. Ready words in host memory.
- Three sessions of 30 iterations, the second in reverse arm order; the first iteration is warm-up. Every result word
  was verified on the card, with new data each iteration. Per-session figures: [sessions.csv](sessions.csv).
- Pattern check: pull at 10 MiB takes 2.89 ms; the engine's own exchange of the same size was measured at 2.91 to
  2.96 ms (VTP36 timeline).

## Result (median of the three sessions' p50, microseconds for the whole call)

| Cards | Message | pull | push to the first card | pull at 32,96,0 | pull at 0,128,0 |
|---|---:|---:|---:|---:|---:|
| 3 | 1 MiB | 355 | 366 | 378 | 376 |
| 3 | 10 MiB | 2887 | 2889 | 3306 | 2949 |
| 2 | 1 MiB | 197 | 232 | | |
| 2 | 10 MiB | 1232 | 1427 | | |

On three cards the R9700 finishes last in every arm, at the same time with and without the push.

The likely reason (from the figures, not a separate run): its own link limits the call. One message out at 7.0 GB/s and
one in at 6.74 GB/s, in turn, is 3.05 ms, and the GLM15 6c2 work found that this card does work in turn. Relief of the
shared path cannot help then. More pieces do not help either (8 and 16 pieces: 3.04 ms, VTP36).

On two XTX the pusher itself is the limit: one thread writes 10.5 GB/s against 13.4 for a pull, and it waits for a whole
step before it copies.

## What the CPU write path showed

A ready word written by the CPU into the card's memory, after the data and an HDP flush with read back, was **not seen**
by a kernel already polling it: the CPU view held the new value and the kernel reached its time bound (every block,
1 MiB, first iteration). With the ready word in host memory, written after the same flush and read back, every word of
every run was correct. Any later design with a CPU write path should keep the ready word in host memory.

The likely cause, not proven: the poll keeps hitting its own copy of the word in the card's L2. The data was right
because nothing read those lines before the ready word. **Rule for any later use: a kernel never touches a line of the
slot before its ready word is seen.**

## Limits

- One pusher thread, which copies a step when the source's flag for it is complete. Another transport could differ; the
  earlier one-shot figure (17 % at 10 MiB, 14 November) does not carry over to this pattern.
- The slot was not tested for faults, lifetime or reuse under error: none of that work follows from this result.
