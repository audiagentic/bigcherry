# qwen27b-2xtx

Qwen3.8-27B IQ8R, two RDNA3 engine ranks with host-memory wht6 all-reduce. Model: [Qwen3.8-27B](../qwen3.8-27b.md). Source: [`engines/radiance/configs/qwen27b-2xtx.yaml`](../../../../../../engines/radiance/configs/qwen27b-2xtx.yaml).

![qwen27b-2xtx: which GPU does what, and what lives in host memory](../images/qwen27b-2xtx.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 0 of 2; Even share of every layer (no tp-ownership); KV cache in VRAM: bf16 keys / int8 values; DFlash drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 1 of 2; Even share of every layer (no tp-ownership); KV cache in VRAM: bf16 keys / int8 values; DFlash drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): not used. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: All-reduce through pinned host memory: p2p off, tp-wire wht6 (host-memory all-reduce wire); Pipelined prefill on, from 256 rows; Host KV tier: auto, 1.5 x the VRAM KV cache, sized by bc-serve; Host KV tier method: overlap; Early prefix publication; Checkpoint slots in pinned host memory, with the drafter's window; Host expert pool 0 MiB: dense model, no experts; ngram-placement disk; a dense model has no n-gram table. No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The two RX 7900 XTX cards form one tensor-parallel world with an even split: every layer runs on both cards, each holding half of the heads and feed-forward rows. The R9700 and the RX 6900 XT are not used.

No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1]` |
| `server.kernels` | `libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libref` |
| `model` | `qwen3.8-27b-iq8r-dflash.rad` |
| `tp` | `2` |
| `tp-wire` | `wht6` |
| `max-model-len` | `8192` |
| `max-num-seqs` | `6` |
| `max-num-batched-tokens` | `4096` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `bf16_i8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `ngram-placement` | `disk` |
| `num-speculative-tokens` | `3` |
| `checkpoint-draft-window` | `true` |
| `kv-cache-method` | `overlap` |
| `prefix-cache-early-publish` | `true` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `none` |
| `p2p` | `off` |
| `pipelined-prefill` | `on` |
| `pipelined-prefill-min-rows` | `256` |
| `x-bigcherry.ranks` | `gfx1100 x 2` |
| `x-bigcherry.memory` | `host-pool-mib 0, host-kv-mib auto` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| `libr3d-bc` override rows for gfx1100 | BigCherry addition | [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| Every rank verifies rank 0's draft tokens | BigCherry addition | [rad0028](../../../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md), [Speculative decoding](../../FEATURES.md#speculative-decoding) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| bf16-key / int8-value KV cache (`bf16_i8`) | BigCherry addition | [rad0050](../../../../../../engines/radiance/patches/rad0050_b16_kv_runtime_contract/SUMMARY.md), [rad0051](../../../../../../engines/radiance/patches/rad0051_b16_kv_kernels/SUMMARY.md), [rad0052](../../../../../../engines/radiance/patches/rad0052_b16_kv_geometries/SUMMARY.md), [Memory management](../../FEATURES.md#memory-management) |
| Pipelined prefill on an int8 trunk from 256 rows (upstream fixes two ranks at 1024 rows; the options are ours) | BigCherry addition | [rad0020](../../../../../../engines/radiance/patches/rad0020_vtp14_tp3_pipelined_prefill/SUMMARY.md), [rad0030](../../../../../../engines/radiance/patches/rad0030_int8_pipelined_prefill/SUMMARY.md), [Prompt processing](../../FEATURES.md#prompt-processing) |
| Host KV tier size derived by bc-serve (`host-kv-mib: auto`, 1.5 x the VRAM KV) | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [Automatic host KV tier](../../../../../../engines/radiance/configs/README.md#automatic-host-kv-tier) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../engines/radiance/configs/README.md) |
| Host KV tier cache method `overlap` (`kv-cache-method`) | BigCherry addition | [rad0082](../../../../../../engines/radiance/patches/rad0082_kv_cache_method/SUMMARY.md) |
| Early prefix publication (`prefix-cache-early-publish`) | BigCherry addition | [rad0083](../../../../../../engines/radiance/patches/rad0083_prefix_early_publish/SUMMARY.md) |
| Upstream kernel libraries used unchanged: `libgeneric_gfx11`, `libgeneric`, `libr3d`, `libref` (`libgeneric_gfx11` is `libgeneric` built unchanged for gfx1100) | Stock | [libr3d](../../../../../../engines/radiance/components/libr3d/README.md), [libgeneric-gfx11](../../../../../../engines/radiance/components/libgeneric-gfx11/README.md) |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| Checkpoint slots, with the drafter's window (`checkpoint-draft-window`) | Stock | native Radiance option |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |
| Tensor parallelism with an even split; all-reduce through host memory (`p2p: "off"`, `tp-wire`) | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Not measured on the current release.

Earlier records (older releases or other settings; not current-release results): [batched-token budget, 2030.0.0](../../../../../evidence/2026-11-28-vtp59-post-bump-concurrency/README.md).

Deeper metrics: [Qwen3.8-27B metrics](../metrics/qwen3.8-27b.md). Configured context and sessions are limits, not measured capacity.
