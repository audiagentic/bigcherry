# RUM79 cache port on Radiance 2.14.0

The component now builds its own prefix index, host tier and file reader from
`9de96b5fa`. The transfer executor stays upstream with hooks for ranks, strict
verification and the step stream. These checks used the CPU backend.

## Request replay

With copy-all selected, all 725 recorded digests at 20-operation intervals
matched. No golden files changed. The unmodified upstream cache ran the same
14,500 operations. To keep request choices aligned despite different hits, the
driver restored the random generator state before each operation and at the reuse
choice. This reproduced every publish and restore family and length. Cumulative
counters and state differed on 13,152 lines. The first differences below explain
why the remaining lines within each run are dependent.

| Sequence | First op | Different lines | Upstream to copy-all and reason |
|---|---:|---:|---|
| roomy | 293 | 607 | A restore loses 5.4. Settle removes six entries because suffixes without their parent cannot hit. |
| mid | 92 | 800 | Stock queues 0.1 twice in one batch. Deduplication lets 1.5 take the fifth slot. |
| small-host | 19 | 845 | Same eviction and key state. Pool holds 6,144 more bytes until the outstanding copy reports. |
| tight-pool | 121 | 779 | Both drop 4.7 and 4.6. Two additional descendants leave the index on settle. |
| tight-pool-ample-host | 86 | 814 | After 2.3 and 2.4 fail promotion, settle removes three entries including an unreachable descendant. |
| full-pool | 10 | 1,985 | Five blocks selected at op 9 are still being copied. Evicting their keys cannot free the sources. The insert has to wait. |
| full-pool-small-host | 27 | 1,793 | Same keys and eviction. Two outstanding sources retain 4,096 bytes. |
| loan-tiny-host | 25 | 1,951 | Trim removes six instead of four. Permanent eviction takes descendants with their parent. |
| loan-small-host | 108 | 1,845 | Restore loses 4.0. One orphan is settled after the reports. |
| loan-ample-host | 267 | 1,733 | Restore loses 2.2. The six-entry subtree leaves the index on settle. |

## Park and restart

The full-pool test parks with room for three four-block conversations in RAM,
restores the newest two and then displaces the parked entries. It checks the
index, eviction front and surplus copies throughout. This exercises selection
and simulated transfers. The three-card exchange release check still requires
two models in one running engine.

The composed 2.13.0 writer saved 12 blocks in three conversations. With the
same explicit identity the 2.14.0 reader restored all three hits. **Expect a
cold first start after the update.** A real 2130.x cache names a different
build, so the identity check refuses it before reading its entries.

For overlap the file puts valuable entries first. Giving every loaded record
the same departure number made expiry stop at a fresh entry before reaching
an older conversation. The regression test writes two four-block conversations
aged zero and twice the expiry interval. Before the fix the older one survived.
Reversing file order in the departure index puts the older one first and
reserves later numbers for subsequent demotions.

## Host cost

Same host compiler at `-O2` with visit counting. One quiet build lease per
series. The default workload has 918,528 entries. The second workload runs
`steps METHOD 16384 16384` with 400 turns and 64 quiet steps per turn.
Times are median / p99 in microseconds.

| Workload | Method | 2.13 | 2.14 |
|---|---|---:|---:|
| Tier tick | copy-all | 137.4 / 167.8 | 138.1 / 172.4 |
| Tier tick | overlap | 59.7 / 96.3 | 59.8 / 113.5 |
| Turn | copy-all | 114.4 / 155.6 | 113.7 / 146.1 |
| Turn | overlap | 138.6 / 252.1 | 136.2 / 270.7 |
| Decode tick | copy-all | 0 / 82.1 | 0 / 81.0 |
| Decode tick | overlap | 0.1 / 20.6 | 0.1 / 20.4 |

Three more overlap pairs alternated 2.13 and 2.14. Investigate a p99
increase if it persists in all three. Both rose twice and fell in the third
pair. Keep the current locking policy. These host timings compare the two
BigCherry versions and do not isolate the cost of upstream's batched locks.

| Pair | Tier tick 2.13 | Tier tick 2.14 | Turn 2.13 | Turn 2.14 |
|---|---:|---:|---:|---:|
| 1 | 60.5 / 93.5 | 59.3 / 107.0 | 142.8 / 292.7 | 150.1 / 318.7 |
| 2 | 60.2 / 93.3 | 59.9 / 102.4 | 139.1 / 252.8 | 163.6 / 304.0 |
| 3 | 59.9 / 87.5 | 59.1 / 87.3 | 141.5 / 288.3 | 139.7 / 265.6 |

## Integrated checks

With the production patch list applied explicitly, including the experimental
park provider hook, the host build passed 167,049 cache checks, 323 memory
cases and 14 rank-selection cases. The expiry fixture removed exactly four
expired blocks and kept the four fresh ones. Trace replay found no violations
of the slot, job, index, front, closure, quarantine or leaf invariants.
