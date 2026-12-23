# qwen4-r9700-iq4r

Qwen4-35B-A3B IQ4R-V4 + DFlash2 on the R9700 alone: no helpers, the owner derives the host pool from the measured plan, n-gram table in host RAM, adaptive draft window over a block of 7; 4 sessions share 1,048,576 tokens and one may use all of it. Model: [Qwen4-35B-A3B](../qwen4-35b-a3b.md). Source: [`engines/radiance/configs/qwen4-r9700-iq4r.yaml`](../../../../../../engines/radiance/configs/qwen4-r9700-iq4r.yaml).

![qwen4-r9700-iq4r: which GPU does what, and what lives in host memory](../images/qwen4-r9700-iq4r.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): not used. gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): not used. gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): Engine · single rank (tp 1); Every layer on this card; Routed experts (IQ4R): whole plane resident, 15.21 GiB in the 2090.27.5 managed plan; KV cache in VRAM: int8, about 11.3 GiB; 4 sessions x 393,216 tokens; DFlash2 drafter in the container: block of 7, adaptive draft window. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: n-gram embedding table in host RAM (ngram-placement ram); Host pool derived from the measured plan: 0 MiB in the 2090.27.5 managed start; Experts that do not fit VRAM would be served from the host pool (placement expert_tiered); Host KV tier off (host-kv-mib 0). Single card: no cross-card traffic. The host link carries the n-gram rows and any expert the card does not keep.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

One R9700 runs the whole model. In the 2090.27.5 managed plan the whole IQ4R expert plane (15.21 GiB) and about 11.3 GiB of int8 KV cache fit in its 32 GB, so the host pool is 0 MiB. The other three cards are not used.

Single card: no cross-card traffic. The host link carries the n-gram rows and any expert the card does not keep.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0]` |
| `server.kernels` | `libr4d,libref` |
| `model` | `qwen4-35b-a3b-iq4r-v4-df2.rad` |
| `tp` | `1` |
| `max-model-len` | not stated: the model's maximum, or what the cache holds |
| `kv-cache-tokens` | `1048576` |
| `max-num-seqs` | `4` |
| `placement` | `expert_tiered` |
| `num-speculative-tokens` | `7` |
| `draft-window` | `adaptive` |
| `kv-cache-dtype` | `i8` |
| `ngram-placement` | `ram` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `none` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `x-bigcherry.ranks` | `gfx1201 x 1` |
| `x-bigcherry.memory` | `host-kv-mib 0` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../engines/radiance/configs/README.md) |
| Upstream kernel libraries used unchanged: `libr4d`, `libref` | Stock | upstream Radiance libraries |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |
| KV cache format `i8` | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

bc-radiance 2090.27.5, managed start (host pool derived 0 MiB), stream-bench: decode 11.19 to 11.33 ms a step at 3.02 to 3.15 tokens a step, 267 to 282 tok/s for one stream; 429 to 464 tok/s aggregate at 4 streams (about 15 ms a step). Time to first token 0.86 s for a cold 8K prompt and 1.75 s for a cold prompt of about 16K tokens ([summary](../../../../../evidence/2026-12-16-qwen4-serving-summary/README.md)).

Earlier records (older releases or other settings; not current-release results): [n-gram placement and draft window, 2090.27.1](../../../../../evidence/2026-12-16-qwen4-iq4r-single-card-adaptive/README.md); [authored host pool, 2090.27.3](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md); [first single-card record and quality, 2050.7.0](../../../../../evidence/2026-12-07-qwen4-iq4r-single-card/README.md).

Deeper metrics: [Qwen4-35B-A3B metrics](../metrics/qwen4-35b-a3b.md). Configured context and sessions are limits, not measured capacity.
