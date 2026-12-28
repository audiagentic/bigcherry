# qwen4-tp2-xtx-iq8r

Qwen4-35B-A3B IQ8R + DFlash2 whole-expert tensor-parallel on the two 7900 XTX alone, experts tiered to host memory, n-gram table in host RAM. A helper card makes it slower; draft depth 4 does not plan. Model: [Qwen4-35B-A3B](../qwen4-35b-a3b.md). Source: [`layouts/radiance/production/qwen4-tp2-xtx-iq8r.yaml`](../../../../../../layouts/radiance/production/qwen4-tp2-xtx-iq8r.yaml).

![qwen4-tp2-xtx-iq8r: which GPU does what, and what lives in host memory](../images/qwen4-tp2-xtx-iq8r.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 0 of 2; Even share of every layer's attention and dense weights; Whole routed experts: 128 of 256 per layer on this rank (expert-split); Expert weights in 64x128 tiles for the int8 expert GEMM (libr3d-bc, from 2090.27.1); KV cache in VRAM: int8; this rank's share of 1,048,688 tokens in all; DFlash2 drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 1 of 2; Even share of every layer's attention and dense weights; Whole routed experts: 128 of 256 per layer on this rank (expert-split); Expert weights in 64x128 tiles for the int8 expert GEMM (libr3d-bc, from 2090.27.1); KV cache in VRAM: int8; this rank's share of 1,048,688 tokens in all; DFlash2 drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): not used. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: All-reduce through pinned host memory: p2p off, tp-wire exact; n-gram embedding table in host RAM (ngram-placement ram); Host pool size derived by bc-serve from the measured plan; Experts the cards do not keep stream from the host pool, about 1 MB a step (config note, 2090.26.0); Host KV tier sized by bc-serve (host-kv-mib auto). No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The two RX 7900 XTX cards form one tensor-parallel world with an even split of the attention and dense weights. The routed experts are not width-sharded: with `expert-split: "128,128"` each card holds 128 whole experts of every layer's 256, and a token's rows go to the card that owns each chosen expert. The int8 expert weights are stored in 64-row x 128-byte tiles, which the expert GEMM reads at close to the card's streaming rate. The R9700 and the RX 6900 XT are not used.

No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1]` |
| `server.kernels` | Composed from `archs.yaml` |
| `model` | `qwen4-35b-a3b-iq8r-df2.rad` |
| `tp` | `2` |
| `tp-wire` | `exact` |
| `max-model-len` | not stated: the model's maximum (with YaRN where the model has it), or what the cache holds |
| `max-num-seqs` | `8` |
| `kv-cache-tokens` | `1048576` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `i8` |
| `num-speculative-tokens` | `3` |
| `draft-hybrid` | `off` |
| `ngram-placement` | `ram` |
| `prefix-resume` | `nearest` |
| `checkpoint-draft-window` | `true` |
| `rope-scaling` | `none` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `p2p` | `off` |
| `expert-split` | `128,128` |
| `x-bigcherry.ranks` | `gfx1100 x 2` |
| `x-bigcherry.min-release` | `2130.7.0` |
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
| Whole routed experts per rank on Qwen4 (`expert-split`) | BigCherry addition | [rad0101](../../../../../../engines/radiance/patches/rad0101_qwen4_whole_expert_split/SUMMARY.md) |
| Qwen4 IQ8R expert weights stored in 64x128 tiles for the int8 expert GEMM (`libr3d-bc`) | BigCherry addition | [tiled layout record](../../../../../evidence/2026-12-16-qwen4-tiled-expert-layout/README.md), [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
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

Release gate (Gate E) on bc-radiance 2130.6.0 at stock power: decode 299.1 tok/s for one 128-token completion, prefill 6,461 tok/s for a prompt of about 1,000 tokens, 243.5 and 718.5 tok/s on ordinary text with one and eight clients, 328.7 and 1064.9 on repetitive text, and 1.38 s to the first token under a mixed load ([Gate E log](../../../../../evidence/2026-11-24-gate-e-runs/README.md)). These check a release; they are not capacity measurements.

On 2090.27.1 the time to first token was 1.42 s for a cold 8K prompt and 4.87 s for one of about 16K tokens ([summary](../../../../../evidence/2026-12-16-qwen4-serving-summary/README.md)).

Earlier records (older releases or other settings; not current-release results): [card layouts compared, 2090.26.0](../../../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md).

Deeper metrics: [Qwen4-35B-A3B metrics](../metrics/qwen4-35b-a3b.md). Configured context and sessions are limits, not measured capacity.
