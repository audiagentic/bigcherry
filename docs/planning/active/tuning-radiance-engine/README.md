# Tuning Radiance Engine

## Order of all open plans, 29 December 2026

Plan items carry this in their `order` and `priority` fields; this list gives the reason. Groups follow the owner's order of 28 December: finish active work, housekeeping, feature standardisation, then model and speed.

| Order | Item | What is next |
|---:|---|---|
| 1 | [RSC44](../run-serving-configuration/RSC44.md) | Save what fits at stop, one card sequence, then overlap by default |
| 2 | [RUM79](../patching-radiance-upstream/RUM79.md) | Radiance 2.14.0: tidy our patches on the present pin once RSC44's pull request is in, then port |
| 2 | [RUM80](../patching-radiance-upstream/RUM80.md) | The check of a new build against recorded results before a release; the script now, first used on RUM79 |
| 3 | [RUM72](../patching-radiance-upstream/RUM72.md) | Card-free steps; the image waits for a build machine |
| 3 | [RUM78](../patching-radiance-upstream/RUM78.md) | Card-free steps now; the first push waits for the owner's token for the new fork host |
| 4 | [RSC67](../run-serving-configuration/RSC67.md) | The replay, after RSC44 |
| 9 | [RSC48](../run-serving-configuration/RSC48.md) | Build the score table patch |
| 10 | [RSC56](../run-serving-configuration/RSC56.md) | Two pieces of a prompt at once |
| 11 | [NCK23](../run-nemochonk-tp3/NCK23.md) | Time one step again, then decide on the joined exchange |

Within the speed group, items that one measurement can settle come before items that need new engine code.

**Open, but waiting; nobody works on these:**

| Order | Item | Waits for |
|---:|---|---|
| 5 | [ENG25](../../completed/tuning-radiance-engine/ENG25.md) | Owner approval to resume route recording during a needed Flash-Next start |
| 5 | [RSC68](../../completed/run-serving-configuration/RSC68.md) | Owner approval to resume layout and helper checks |
| 8 | [GLM16](../../completed/run-glimmer-tp3/GLM16.md) | Radiance 2.14 to repeat the exchange grid at 20–36 rows |
| 12 | [GLM11](../run-glimmer-tp3/GLM11.md) | A faster RDNA3 kernel from upstream or a fork |
| 13 | [RSC65](../run-serving-configuration/RSC65.md) | The hang to come back; the stall report now names the rank |
| 14 | [RUM57](../patching-radiance-upstream/RUM57.md) | Real prompts that put clearly more than 3 % of routes on the 6900 XT |
| 15 | [HL02](../run-radiance-host-link/HL02.md) | A trace that shows the helper copies as the limit |
| 16 | [ENG24](ENG24.md) | The owner; set aside until GLM11 and others are done, and GLM11 has no end date |
| 17 | [PWR03](../run-power-efficiency/PWR03.md) | The owner's permission for changes to the host |
| 18 | [RWQ01](../patching-radiance-wire-quality/RWQ01.md) | The owner accepting a wire that is not exact |
| 19 | [RUM22](../patching-radiance-upstream/RUM22.md) | A wish for a DeepSeek model again |
| 20 | [ENG23](../../completed/tuning-radiance-engine/ENG23.md) | Running replies stalling noticeably during long prompts, or a longer run showing that live passes cost steps |
| 21 | [HY01](../run-hy41/HY01.md) | RUM79 part B and owner approval for the model download |

[RUM71](../patching-radiance-upstream/RUM71.md), the fork scan, runs beside all of this and does not close. [ENG22](../../completed/tuning-radiance-engine/ENG22.md) (drafting) closed on 29 December.

## Earlier

ENG18 is closed. [ENG04](../../completed/tuning-radiance-engine/ENG04.md) is finished, the cache formats are decided. [ENG07](../../completed/tuning-radiance-engine/ENG07.md) went into [RSC48](../run-serving-configuration/RSC48.md) and [ENG10](../../completed/tuning-radiance-engine/ENG10.md) into [RSC44](../run-serving-configuration/RSC44.md). The ranking below is history.

## Priorities from the 22 December 2026 roster

See the [27 configurations, historical baselines and test criteria](../../../evidence/2026-12-22-radiance-feature-review/README.md). Use [ENG18](../../completed/tuning-radiance-engine/ENG18.md) for existing engine features and [RSC39](../../completed/run-serving-configuration/RSC39.md) for shared coverage. These rankings order tests within each objective. Existing model owners retain their work.

| Order | Cache | Throughput |
|---|---|---|
| 1 | Qwen4 TP2 IQ4R full fills at 393216 × 4 then 1048576 × 2 | Done: Glimmer pipelined prefill, [GLM10](../../completed/run-glimmer-tp3/GLM10.md) |
| 2 | Qwen27B long eviction and restore under pressure with [RSC31](../../completed/run-serving-configuration/RSC31.md) | Flash-Next adaptive draft and [ENG21](../../completed/tuning-radiance-engine/ENG21.md) helper wait attribution |
| 3 | Flash-Next equal-slot i8 vs BF16/I8 | Glimmer and Qwen4 DFlash2 policy only where live acceptance warrants it |

NCK13 quality gates Nano promotion independently. Use the existing leased trials and reuse the results for RUM66 where build and workload match. Critical-path attribution moved from ENG01 to ENG21, VTP36 and GLM15. Keep VTP55 tied to measured launch costs and RAD10 independent for correctness.

ENG18 absorbed ENG02 speculation work. Keep the ENG04, ENG07 and ENG10 research separate from current capacity tests. See [Flash-Next execution status](../../../archive/planning/FLASHNEXT_EXECUTION_STATUS.md) for historical evidence and tail sizes.

[ENG23](../../completed/tuning-radiance-engine/ENG23.md) holds the gaps between steps, from the overlap survey of 27 December 2026.
