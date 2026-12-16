# flashnext-r9700

Flash-Next on the R9700 alone: no helpers, the experts tiered to host memory. Model: [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md). Source: [`engines/radiance/configs/flashnext-r9700.yaml`](../../../../../../engines/radiance/configs/flashnext-r9700.yaml).

![flashnext-r9700: which GPU does what, and what lives in host memory](../images/flashnext-r9700.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): not used. gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): not used. gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): Engine · single rank (tp 1), no helpers; All 48 layers; VRAM keeps the experts that fit, the rest are in the host pool; KV cache in VRAM: fp8 (E4M3 rows, rad0049); 1 session x 8,192 tokens; MTP drafter in the container: 3 draft tokens. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: Engine host pool: experts no card holds (placement expert_tiered); Host pool size derived by bc-serve from the measured plan; Host KV tier off (host-kv-mib 0); Checkpoints every 4,096 tokens. Disk: n-gram table on disk (ngram-placement disk). Single card: no cross-card traffic. The host link carries the experts served from the host pool.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The R9700 runs Flash-Next alone with no helpers: one session of up to 8,192 tokens, the experts that fit its VRAM kept there and the rest served from a pinned host pool, and the n-gram table on disk. The other three cards are not used.

Single card: no cross-card traffic. The host link carries the experts served from the host pool.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0]` |
| `server.kernels` | `libr4d-bc,libr4d,libref` |
| `model` | `qwen3.8-next-flash-fp8-iq4r-moe.rad` |
| `tp` | `1` |
| `max-model-len` | `8192` |
| `max-num-seqs` | `1` |
| `max-num-batched-tokens` | `64` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `fp8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `ngram-placement` | `disk` |
| `num-speculative-tokens` | `3` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `none` |
| `x-bigcherry.ranks` | `gfx1201 x 1` |
| `x-bigcherry.memory` | `host-kv-mib 0` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| Flash-Next E4M3 (fp8) KV attention rows and architecture admission | BigCherry addition | [rad0049](../../../../../../engines/radiance/patches/rad0049_qwen4exp_e4m3_kv/SUMMARY.md) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../engines/radiance/configs/README.md) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| Upstream kernel libraries used unchanged: `libr4d`, `libref` | Stock | upstream Radiance libraries |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Not measured on the current release.

Deeper metrics: [Qwen3.8-Flash-Next metrics](../metrics/qwen3.8-flash-next.md). Configured context and sessions are limits, not measured capacity.
