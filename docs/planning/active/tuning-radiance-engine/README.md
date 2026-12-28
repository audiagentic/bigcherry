# Tuning Radiance Engine

**28 December 2026: next here: [ENG24](ENG24.md)** (design only): the vision tower on one card, copied in when an image arrives. ENG18 is closed. Open for later, nobody works on them now: [ENG22](ENG22.md) (drafting) and [ENG23](ENG23.md) (scheduler). [ENG04](../../completed/tuning-radiance-engine/ENG04.md) is finished, the cache formats are decided. [ENG07](../../completed/tuning-radiance-engine/ENG07.md) went into [RSC48](../run-serving-configuration/RSC48.md) and [ENG10](../../completed/tuning-radiance-engine/ENG10.md) into [RSC44](../run-serving-configuration/RSC44.md). The ranking below is history.

## Priorities from the 22 December 2026 roster

See the [27 configurations, historical baselines and test criteria](../../../evidence/2026-12-22-radiance-feature-review/README.md). Use [ENG18](../../completed/tuning-radiance-engine/ENG18.md) for existing engine features and [RSC39](../../completed/run-serving-configuration/RSC39.md) for shared coverage. These rankings order tests within each objective. Existing model owners retain their work.

| Order | Cache | Throughput |
|---|---|---|
| 1 | Qwen4 TP2 IQ4R full fills at 393216 × 4 then 1048576 × 2 | Done: Glimmer pipelined prefill, [GLM10](../../completed/run-glimmer-tp3/GLM10.md) |
| 2 | Qwen27B long eviction and restore under pressure with [RSC31](../../completed/run-serving-configuration/RSC31.md) | Flash-Next adaptive draft and [ENG21](../../completed/tuning-radiance-engine/ENG21.md) helper wait attribution |
| 3 | Flash-Next equal-slot i8 vs BF16/I8 | Glimmer and Qwen4 DFlash2 policy only where live acceptance warrants it |

NCK13 quality gates Nano promotion independently. Use the existing leased trials and reuse the results for RUM66 where build and workload match. Critical-path attribution moved from ENG01 to ENG21, VTP36 and GLM15. Keep VTP55 tied to measured launch costs and RAD10 independent for correctness.

ENG18 absorbed ENG02 speculation work. Keep the ENG04, ENG07 and ENG10 research separate from current capacity tests. See [Flash-Next execution status](../../../archive/planning/FLASHNEXT_EXECUTION_STATUS.md) for historical evidence and tail sizes.

[ENG23](../../active/tuning-radiance-engine/ENG23.md) holds the gaps between steps, from the overlap survey of 27 December 2026.
