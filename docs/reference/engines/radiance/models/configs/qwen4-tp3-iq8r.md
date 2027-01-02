# qwen4-tp3-iq8r

Qwen4-35B-A3B IQ8R + DFlash2 tensor-parallel over two RX 7900 XTX and one Radeon AI PRO R9700, with whole experts on the cards. Draft depth 4 does not plan. Model: [Qwen4-35B-A3B](../qwen4-35b-a3b.md). Source: [`layouts/radiance/production/qwen4-tp3-iq8r.yaml`](../../../../../../layouts/radiance/production/qwen4-tp3-iq8r.yaml).

![qwen4-tp3-iq8r: which GPU does what, and what lives in host memory](../images/qwen4-tp3-iq8r.svg)

Text alternative: the two RX 7900 XTX cards (ranks 0 and 1) hold the attention and dense weights, the INT8 KV cache and 86 whole experts a layer each. The Radeon AI PRO R9700 (rank 2) holds 84 whole experts a layer and no cache, and computes its share of the dense layers. The RX 6900 XT is not used. Host RAM holds the all-reduce buffers, the n-gram table and the host KV tier.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

Three ranks form one tensor-parallel world. The routed experts are not width-sharded: with `expert-split: "86,86,84"` each card holds whole experts, and a token's rows go to the card that owns each chosen expert. Attention, and with it the KV cache, is on the two XTX only; the R9700 has no cache, so its memory goes to experts. Every expert is on a card, and the cache takes the rest: about 1.4 million tokens, shared by 8 sessions.

One session is limited to 1,048,576 tokens, the length the model is trained to; the cache above that is shared by other sessions.

No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1, 2]` |
| `server.kernels` | Composed from `archs.yaml` |
| `model` | `qwen4-35b-a3b-iq8r-df2.rad` |
| `tp` | `3` |
| `tp-wire` | `exact` |
| `max-num-seqs` | `8` |
| `max-model-len` | `1048576` |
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
| `expert-split` | `86,86,84` |
| `x-bigcherry.ranks` | `gfx1100 x 2, gfx1201 x 1` |
| `x-bigcherry.tuning` | `tune-pin all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1` |
| `x-bigcherry.min-release` | `2140.7.0` |
| `x-bigcherry.memory` | `host-kv-mib auto` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../layouts/radiance/README.md#power-profile) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| `libr3d-bc` override rows for gfx1100 | BigCherry addition | [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| The drafter's candidates are rescored with the exact head on three unequal vocabulary shards | BigCherry addition | [rad0153](../../../../../../engines/radiance/patches/rad0153_rsc69_draft_vocab_spans/SUMMARY.md) |
| Every rank verifies rank 0's draft tokens | BigCherry addition | [rad0028](../../../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md), [Speculative decoding](../../FEATURES.md#speculative-decoding) |
| Whole routed experts per rank on Qwen4 (`expert-split`) | BigCherry addition | [rad0101](../../../../../../engines/radiance/patches/rad0101_qwen4_whole_expert_split/SUMMARY.md), [rad0155](../../../../../../engines/radiance/patches/rad0155_expert_split/SUMMARY.md) |
| Qwen4 IQ8R expert weights stored in 64x128 tiles for the int8 expert GEMM (`libr3d-bc`) | BigCherry addition | [tiled layout record](../../../../../evidence/2026-12-16-qwen4-tiled-expert-layout/README.md), [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| Host KV tier size derived by bc-serve (`host-kv-mib: auto`, 1.5 x the VRAM KV) | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [Automatic host KV tier](../../../../../../layouts/radiance/README.md#automatic-host-kv-tier) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../layouts/radiance/README.md) |
| Upstream kernel libraries used unchanged: `libgeneric_gfx11`, `libgeneric`, `libr3d`, `libref` (`libgeneric_gfx11` is `libgeneric` built unchanged for gfx1100) | Stock | [libr3d](../../../../../../engines/radiance/components/libr3d/README.md), [libgeneric-gfx11](../../../../../../engines/radiance/components/libgeneric-gfx11/README.md) |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`) | Stock | native Radiance option |
| KV cache format `i8` | Stock | native Radiance option |
| Tensor parallelism over three ranks; all-reduce through host memory (`p2p: "off"`, `tp-wire`) | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Went to production on 30 December 2026 without a release test (owner). The engine sizes the cache: 1,395,104 tokens in the start log of the measured arm, shared by 8 sessions of at most 1,048,576.

The figures of the current release are on the [model page](../qwen4-35b-a3b.md#performance).

Against the two-XTX layout it replaced: [measurements of 30 December 2026](../../../../../evidence/2026-12-30-qwen4-three-cards/README.md) (more cache with no expert in host memory, more tokens/s, a slower cold prompt).

Deeper metrics: [Qwen4-35B-A3B metrics](../metrics/qwen4-35b-a3b.md). Configured context and sessions are limits, not measured capacity.
