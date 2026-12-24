---
id: NCK27
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-23T20:18:45.761730+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: M
---

# NemoChonk pins about 65 GiB of host memory for experts that are already on the cards

## Description

The shipped layout `nemochonk-tp3-xtx` keeps every expert on its three cards, yet the engine pins a host pool sized as if none fitted. That memory is then missing for the RAM cache of conversations.

From one start on bc-radiance 2121.1.x with a cache of 1,048,576 tokens (2026-12-23 UTC, 188.54 GiB of RAM):

| | Value |
|---|---|
| Experts on the cards | all; no promotions, 37 host pool slots used on each rank |
| Host pool the launcher derives | 18,336 MiB a rank, 55,008 MiB in all |
| Host pool the engine reports | 21.52 GiB a rank, 64.56 GiB in all |
| Pinned by the process | 68.00 GiB |
| Weights that belong in host memory | 3.61 GiB (token table, vision tower) |

Found while reviewing the session limits (RSC48). It does not come from that change: the cache size was the same before it.

## Steps

1. [ ] Unit test that reproduces the wrong pool from the numbers above.
2. [ ] Report the resident experts of each rank in the engine's plan, taken from the final per-rank pools.
3. [ ] Use them in the launcher's pool calculation.
4. [ ] Card run: start, one long prompt, one image, 1 and 8 clients, against the same release without the change.

Not assigned yet. bigcherry-3 reviews.

## Detailed Solution & Technical Design

**Cause.** The launcher derives `experts / ranks + host tables + 1,024 MiB`, unless the engine says that all experts are resident; then it derives 0. The numbers match exactly: 49,627,004,928 / 3 bytes + 1,536 MiB + 1,024 MiB = 18,336 MiB.

The engine never says so for this layout:

1. `bc_plan_memory_note` (patch rad0011) writes the plan with one expert budget for all ranks. For this layout that is 10.29 GiB, too small for 14.80 and 16.61 GiB of experts.
2. Only later does the engine give each rank its own pools: first upstream's step for uneven ranks, then `nano_resident` (patch rad0126). After it, every rank holds all its experts.
3. `p1_producer.cpp` calculates `unowned_expert_resident_bytes` from the plan of step 1, so it finds that they do not fit.

**Change.** The plan carries one more number for each card, `engine_expert_resident`: the experts its final weights pool holds beside static weights and the mover's spare slots. The producer uses it where it is present.

- Compute it with the same function that sets the pools, called from both places. No second formula, and no model name in the launcher.
- All ranks resident: pool 0, as on other layouts whose experts all fit. The engine adds what the token table and the vision tower need.
- Some ranks not resident: the pool is one number for all ranks, so it must cover the rank with the most experts off its card.
- The number is missing (older engine): today's calculation.

**Open points for the implementer.**

- Whether the measuring start reaches the per-rank step before it writes its result. If not, the calculation has to move, not the report.
- Why the engine reports 21.52 GiB a rank when 18,336 MiB were requested. The difference is 3.61 GiB, the weights placed in host memory, so it is probably added on top. Confirm it.
- The config asks for `host-pool-mib: 8192`. Check that this value cannot win over the derived 0.

## Code Samples & Guidance

```
# engine, after the per-rank pools are final
resident[i] = min(experts[i], max(0, weights_pool[i] - statics[i] - mover_spares[i]))

# launcher, p1_producer.cpp
if every card has engine_expert_resident:
    resident   = sum(resident[i])
    beyond_max = max(experts[i] - resident[i])
else:
    today's calculation

# launcher, s8_rules.cpp, derived_host_pool_mib
if no helpers and resident >= experts: 0
elif beyond_max known:                 tables + beyond_max + staging + margin
else:                                  tables + experts / ranks + staging + margin
```

Refuse a plan where `resident[i]` is negative or larger than `experts[i]`.

## Files

`engines/radiance/patches/rad0011_plan_memory/`, `engines/radiance/patches/rad0126_nck06_nemochonk/`, and in `engines/radiance/components/serving/`: `v2/p1_producer.cpp`, `v2/p1_measurement.*`, `v2/s8_rules.*`, `contract/serving.toml`, with their tests.

## Validation

Tests without a card: this layout's numbers give 0; one rank short gives the pool of that rank; the number missing gives today's result; layouts with equal ranks and with helpers keep their pools; wrong values are refused.

On the cards: the numbers of the table above before and after, equal greedy output, decode and prompt speed, a prompt near the full length, and an image request, because the vision tower is read from host memory.

## Effort & Risk

Medium. The risk is a pool that is too small: an expert that does not fit then has no place and the start fails or stalls. All-resident is therefore taken only from the final pools, never from an estimate.

## Standards



## Acceptance Criteria

- `nemochonk-tp3-xtx` pins no more than its host tables, staging and checkpoints need. The expected gain is about 60 GiB.
- Output is identical and speed is unchanged.
- No other shipped layout gets a different pool, unless its ranks are uneven and the reason is recorded here.

## Notes

### Immediate residency correction, 2026-12-24

Restore kv-cache-tokens 1,048,576 pending the per-rank fix. Keep eight sessions, no max-model-len and the model maximum of 1,048,576 per session. Two leased stock starts with fresh bc-serve measurement stores on build 1091e75649c0236e09e6569ee2dfc1fa used the same 164/164/184 placement, BF16, host KV off and no exchange pin. Both raised the requested 8,192 MiB host pool to 18,336 per rank. Each cold 32,768-token completion generated one token with none cached.

| Layout | Usable shared tokens | R9700 usable slots of 5,336 | Cold seconds | R9700 promotions / demotions |
|---|---:|---:|---:|---:|
| Main at 0a3a01eb5 | 1,991,792 | 121 | 44.69 | 851 / 940 |
| Restore the shared budget | 1,048,640 | 5,336 | 9.34 | 0 / 0 |

Counters cover the full starts. Main also served an immediate repeat with 30,720 cached in 2.82 s. The corrected start reported every rank resident and zero staging or transfers. Its per-rank fit target was 1,243,772 before the explicit budget constrained allocation. The uncapped launcher's common token floor prevents the resident split when the enlarged host pool allows more KV than fits beside all experts. The earlier 1,243,872 result used a direct engine start with an 8,192 MiB pool. The launcher and direct runs are different configurations.

Of the 22 surviving layouts from #3632 all passed native explain. The six dense layouts have no expert spill. The ten Flash-Next layouts state 524,288 shared tokens and five Qwen4 layouts including two candidates state 1,048,576. Only NemoChonk lost its explicit budget. The [session limits inventory](../../../evidence/2026-12-24-session-limits/README.md) records partial residency for several Flash-Next and Qwen4 layouts. Those records cover different builds and cache sizes. This screen does not establish fresh GPU residency on every layout. Keep NCK27 open for the per-rank pool correction.

## Change Log

- 2026-12-23T20:18:45.761730+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T10:06:58.731443+00:00 (updated-by): Updated: section:notes
