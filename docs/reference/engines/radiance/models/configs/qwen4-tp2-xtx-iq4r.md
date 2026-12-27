# qwen4-tp2-xtx-iq4r

Qwen4-35B-A3B IQ4R-V4 + DFlash2 tensor-parallel on the two 7900 XTX alone, experts tiered to host memory, n-gram table in host RAM. Measured on 2090.21.4: 10.75 ms a decode step, 229 tok/s one stream, about 600 tok/s at four streams, cold 8K prompt 1.1 s, 27K 2.7 s. Model: [Qwen4-35B-A3B](../qwen4-35b-a3b.md). Source: [`layouts/radiance/test/qwen4-tp2-xtx-iq4r.yaml`](../../../../../../layouts/radiance/test/qwen4-tp2-xtx-iq4r.yaml).

![qwen4-tp2-xtx-iq4r: which GPU does what, and what lives in host memory](../images/qwen4-tp2-xtx-iq4r.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 0 of 2; Even share of every layer's attention and dense weights; Routed experts (IQ4R) width-sharded across both ranks; whole plane resident, 7.62 GiB a card in the 2090.27.5 managed plan; KV cache in VRAM: int8; 8 sessions, max 1,048,576 tokens; DFlash2 drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 1 of 2; Even share of every layer's attention and dense weights; Routed experts (IQ4R) width-sharded across both ranks; whole plane resident, 7.62 GiB a card in the 2090.27.5 managed plan; KV cache in VRAM: int8; 8 sessions, max 1,048,576 tokens; DFlash2 drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): not used. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: All-reduce through pinned host memory: p2p off, tp-wire exact; n-gram embedding table in host RAM (ngram-placement ram); Host pool derived from the measured plan: 0 MiB in the 2090.27.5 managed start; Experts that do not fit VRAM would be served from the host pool (placement expert_tiered); Host KV tier sized by bc-serve (host-kv-mib auto). No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The two RX 7900 XTX cards form one tensor-parallel world with an even split of the attention and dense weights. The routed experts are width-sharded across both cards, as upstream does by default; in the 2090.27.5 managed plan the whole expert plane fits, 7.62 GiB on each card. The R9700 and the RX 6900 XT are not used.

No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1]` |
| `server.kernels` | `libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libref` |
| `model` | `qwen4-35b-a3b-iq4r-v4-df2.rad` |
| `tp` | `2` |
| `tp-wire` | `exact` |
| `max-model-len` | not stated: the model's maximum (with YaRN where the model has it), or what the cache holds |
| `max-num-seqs` | `8` |
| `kv-cache-tokens` | `1048576` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `i8` |
| `num-speculative-tokens` | `3` |
| `ngram-placement` | `ram` |
| `prefix-resume` | `nearest` |
| `checkpoint-draft-window` | `true` |
| `rope-scaling` | `none` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `p2p` | `off` |
| `x-bigcherry.ranks` | `gfx1100 x 2` |
| `x-bigcherry.memory` | `host-kv-mib auto` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../layouts/radiance/README.md#power-profile) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| `libr3d-bc` override rows for gfx1100 | BigCherry addition | [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| Every rank verifies rank 0's draft tokens | BigCherry addition | [rad0028](../../../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md), [Speculative decoding](../../FEATURES.md#speculative-decoding) |
| Host KV tier size derived by bc-serve (`host-kv-mib: auto`, 1.5 x the VRAM KV) | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [Automatic host KV tier](../../../../../../layouts/radiance/README.md#automatic-host-kv-tier) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../layouts/radiance/README.md) |
| Upstream kernel libraries used unchanged: `libgeneric_gfx11`, `libgeneric`, `libr3d`, `libref` (`libgeneric_gfx11` is `libgeneric` built unchanged for gfx1100) | Stock | [libr3d](../../../../../../engines/radiance/components/libr3d/README.md), [libgeneric-gfx11](../../../../../../engines/radiance/components/libgeneric-gfx11/README.md) |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`) | Stock | native Radiance option |
| KV cache format `i8` | Stock | native Radiance option |
| Tensor parallelism with an even split; all-reduce through host memory (`p2p: "off"`, `tp-wire`) | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

bc-radiance 2090.27.5, managed start without an authored host pool (derived 0 MiB), stream-bench: decode 10.78 ms a step at 2.5 to 2.82 tokens a step, 232 to 262 tok/s for one stream; 346 tok/s aggregate at 4 streams (13.2 ms a step). Time to first token 1.45 s for a cold 8K prompt and 2.92 s for a cold prompt of about 16K tokens ([summary](../../../../../evidence/2026-12-16-qwen4-serving-summary/README.md)).

Earlier records (older releases or other settings; not current-release results): [helper layouts compared, 2090.21.4](../../../../../evidence/2026-12-15-qwen4-helper-layouts/README.md); [draft depth and context, 2090.11.1 and 2090.13.1](../../../../../evidence/2026-12-14-qwen4-tp2-xtx-contexts/README.md).

Deeper metrics: [Qwen4-35B-A3B metrics](../metrics/qwen4-35b-a3b.md). Configured context and sessions are limits, not measured capacity.
