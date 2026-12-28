# RUM57 prompt replay

A plan learned from mixed traffic left almost no modeled gain on prose.
A plan learned from code alone left room for improvement after a shift.
Neither result establishes that a live exchange pays for itself.

Run `python3 tools/lab/radiance/rum57_prompt_replay.py RECORDING` on the
[headroom recording](../2026-12-23-live-moves-headroom/README.md) with
`own.npy`, `R/phases.log` and `R/heat/`. The [output](replay.txt) reports
the sum over 45 layers of the slowest helper's modeled milliseconds for
2,048 rows. Each layer has ten routes per row. The fits from 16 December
use 560 µs plus 0.24 µs per route on either XTX and 1,700 µs plus 1.91 µs
per route on the tail. There is no charge below half an expected route.

Use only complete five-interval windows (about ten seconds) within a phase.
Rank by counts from code A or all A phases, preserving engine ownership
and each helper's total capacity. Put the coldest helper experts on the
tail and balance the others by layer on the XTX pair. This approximates
a learned start. The first window of each B phase determines one list
of same-layer exchanges. Score its prefixes and full map on later windows
of that phase. Hindsight recomputes the greedy map on each scoring window.

| Start and new traffic | Static ms | Exchanges | Saving after 12 | Saving after 40 | Full saving |
|---|---:|---:|---:|---:|---:|
| Recorded → prose | 238.60 | 231 | 6.95 | 28.45 | 96.50 |
| Code → prose | 212.55 | 208 | 10.32 | 26.04 | 77.83 |
| Mixed → prose | 124.48 | 1 | 0.00 | 0.00 | 0.00 |
| Code → other languages | 189.74 | 181 | 8.40 | 18.53 | 55.71 |
| Mixed → other languages | 130.57 | 20 | 2.60 | 2.77 | 2.77 |

Savings are per chunk before costs. Prefixes stop at the plan length.
At the historical stress rate of four exchanges per second, 208 exchanges
would require 52 idle seconds, longer than the entire 34-second prose B
phase. The generator ran eight workers and paused three seconds **after**
each phase. Those gaps do not establish idle time within a shift. Even
12 exchanges in a gap would need demand to persist into the next burst.
For code to prose, a 12-exchange plan breaks even only if all costs plus
uncertainty are below 10.32 ms times the remaining matching chunks.

One recording, two held-out prose windows, mixed prompt and decode counts,
old costs and no measured migration or admission delay limit the result.
The static-to-mixed difference of 114.12 ms is a hypothesis for the cold
prompt screen. Real rankings can change engine ownership. No movement
or default change is justified by this replay alone.
