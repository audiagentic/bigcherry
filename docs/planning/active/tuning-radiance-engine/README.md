# Tuning Radiance Engine

## Order of all open plans, 30 December 2026

Plan items carry this in their `order` field, with their `priority` beside it; this list gives the order and what is next. Reviewed on 29 December at the owner's request.

| Order | Item | What is next |
|---:|---|---|
| 1 | [RUM81](../patching-radiance-upstream/RUM81.md) | Public fork pages: correct the review findings, publish, read them on both hosts (bigcherry-2) |
| 2 | [RUM88](../patching-radiance-upstream/RUM88.md) | One tool writes the release figures (bigcherry-2); Flash-Next measured again with today's settings (bigcherry-4) |
| 2 | [RUM89](../patching-radiance-upstream/RUM89.md) | One place for each thing, then home and engine page in a new order; with the RUM88 tool (bigcherry-2) |
| 2 | [RUM83](../patching-radiance-upstream/RUM83.md) | One read-only source copy per pin: design settled, first PR (bigcherry-5) |
| 2 | [RUM90](../patching-radiance-upstream/RUM90.md) | Builds clean up after themselves: 690 GiB today (owner) |
| 3 | [RSC44](../run-serving-configuration/RSC44.md) | After the 2.14.0 release: overlap by default |
| 3 | [RSC70](../run-serving-configuration/RSC70.md) | Flash-Next with a cache of 1,048,576 tokens and its cost in speed (owner), then up to about 1.3 million, then the 16/8 cache |
| 3 | [RSC69](../run-serving-configuration/RSC69.md) | Qwen4 on three cards: the drafter is repaired; pairs, long sessions and quality of the best candidate, then seven drafts alone (owner) |
| 3 | [RSC72](../run-serving-configuration/RSC72.md) | Which card holds how many experts: a table before the start, and a stated share for the engine card (owner) |
| 3 | [RUM91](../patching-radiance-upstream/RUM91.md) | Upstream features we do not use yet, images on 2.14 first (owner) |
| 4 | [RSC71](../run-serving-configuration/RSC71.md) | Shorter start of Flash-Next; the model drive is the limit (owner) |
| 4 | [RUM82](../patching-radiance-upstream/RUM82.md) | Glimmer prompt and NemoChonk decode losses after the 2.14.0 release |
| 4 | [RUM84](../patching-radiance-upstream/RUM84.md) | Comparison gate fixes, then one command for a pin bump |
| 4 | [RUM85](../patching-radiance-upstream/RUM85.md) | ROCm 10.1 against 7.2.4: build the repeatable compiler, card-free |
| 6 | [RUM72](../patching-radiance-upstream/RUM72.md) | Card-free steps; the image waits for a build machine |
| 7 | [HY01](../run-hy41/HY01.md) | The file is here and checked against Tencent's release; next a test layout for the R9700 alone, then one start |
| 8 | [RSC67](../run-serving-configuration/RSC67.md) | The replay, card-free, can start now; then one 27B pair |
| 10 | [RSC48](../run-serving-configuration/RSC48.md) | Build the score table patch |
| 10 | [ENG26](ENG26.md) | Block length by measured speed: the replay from stored runs, card-free (owner) |
| 10 | [ENG27](ENG27.md) | Drafts copied from text already seen: the replay of stored sessions, card-free (owner) |
| 11 | [RSC56](../run-serving-configuration/RSC56.md) | Two pieces of a prompt at once |
| 12 | [NCK23](../run-nemochonk-tp3/NCK23.md) | Time one step again, then decide on the joined exchange |
| 12 | [RUM87](../patching-radiance-upstream/RUM87.md) | A parked model cannot resume after another model is refused in one engine |

The documentation items (1 and 2) go ahead of new speed work, by the owner's wish of 30 December. Card runs already under way continue beside them.

Within the speed group, items that one measurement can settle come before items that need new engine code.

**Open, but waiting; nobody works on these:**

| Order | Item | Waits for |
|---:|---|---|
| 13 | [ENG25](../../completed/tuning-radiance-engine/ENG25.md) | Owner approval to resume route recording during a needed Flash-Next start |
| 13 | [RSC68](../../completed/run-serving-configuration/RSC68.md) | Owner approval to resume layout and helper checks |
| 14 | [GLM11](../run-glimmer-tp3/GLM11.md) | To be checked again against the kernels of 2.14.0; otherwise a faster RDNA3 kernel from upstream or a fork |
| 15 | [RSC65](../run-serving-configuration/RSC65.md) | The hang to come back; the stall report now names the rank |
| 16 | [RUM57](../patching-radiance-upstream/RUM57.md) | Real prompts that put clearly more than 3 % of routes on the 6900 XT |
| 17 | [HL02](../run-radiance-host-link/HL02.md) | A trace that shows the helper copies as the limit |
| 18 | [ENG24](ENG24.md) | The owner; set aside until GLM11 and others are done, and GLM11 has no end date |
| 19 | [PWR03](../run-power-efficiency/PWR03.md) | The owner's permission for changes to the host |
| 20 | [RWQ01](../patching-radiance-wire-quality/RWQ01.md) | The owner accepting a wire that is not exact |
| 21 | [RUM22](../patching-radiance-upstream/RUM22.md) | A wish for a DeepSeek model again |
| 22 | [ENG23](../../completed/tuning-radiance-engine/ENG23.md) | Running replies stalling noticeably during long prompts, or a longer run showing that live passes cost steps |

[RUM71](../patching-radiance-upstream/RUM71.md), the fork scan, runs beside all of this and does not close. [ENG22](../../completed/tuning-radiance-engine/ENG22.md) (drafting) closed on 29 December. [RUM78](../../completed/patching-radiance-upstream/RUM78.md) (the fork on both hosts, order 2) closed the same day: 2130.10.0 reached both unattended.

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
