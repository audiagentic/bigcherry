# qwen27b-tp3-long-q8

The long-context variant configures up to 819,200 tokens per session with `yarn:4` and eight session slots. This is not a measured capacity of eight full-length sessions. Model: [Qwen3.8-27B](../qwen3.8-27b.md). Source: [`engines/radiance/configs/qwen27b-tp3-long-q8.yaml`](../../../../../../engines/radiance/configs/qwen27b-tp3-long-q8.yaml).

![qwen27b-tp3-long-q8: which GPU does what, and what lives in host memory](../images/qwen27b-tp3-long-q8.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 0 of 3; Its share of every layer (tp-ownership): KV heads 1, feed-forward rows 6,656, delta-net key/value heads 6/18; KV cache in VRAM: bf16 keys / int8 values, for its 1 KV head; Own VRAM split: its weights, then a KV pool from the free memory (rad0029); DFlash drafter in the container: 7 draft tokens for one sequence, 3 from 2 decoding sequences; Verifies rank 0's draft tokens (rad0028). gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 1 of 3; Its share of every layer (tp-ownership): KV heads 1, feed-forward rows 6,656, delta-net key/value heads 6/18; KV cache in VRAM: bf16 keys / int8 values, for its 1 KV head; Own VRAM split: its weights, then a KV pool from the free memory (rad0029); DFlash drafter in the container: 7 draft tokens for one sequence, 3 from 2 decoding sequences; Verifies rank 0's draft tokens (rad0028). gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): Engine · tensor-parallel rank 2 of 3; Its share of every layer (tp-ownership): KV heads 2, feed-forward rows 4,096, delta-net key/value heads 4/12; KV cache in VRAM: bf16 keys / int8 values, for its 2 KV heads; Own VRAM split: its weights, then a KV pool from the free memory (rad0029); DFlash drafter in the container: 7 draft tokens for one sequence, 3 from 2 decoding sequences; Verifies rank 0's draft tokens (rad0028). gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): not used. Host RAM: All-reduce through pinned host memory: p2p off, tp-wire exact; Link-weighted two-shot all-reduce (tune-pin: ts_pieces 4, ts_once, ts_duplex); Pipelined prefill on, from 256 rows; Prefill governor: budget 1.5 x the largest request; prompts up to 16,384 tokens never held; Host KV tier: auto, 1.5 x the VRAM KV cache, sized by bc-serve; Host KV tier method: overlap; Early prefix publication; Checkpoint slots in pinned host memory, with the drafter's window; Host expert pool 0 MiB: dense model, no experts; ngram-placement disk; a dense model has no n-gram table. No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The three cards form one tensor-parallel world: every layer runs on all three at once, each card holding its own share of the attention heads, feed-forward rows and delta-net heads. The split is uneven (`tp-ownership: "kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12"`): the R9700 has more memory, so it takes two of the four KV heads and with them more of the KV cache, and fewer feed-forward rows and delta-net heads, which keeps the per-step work of the three ranks close. Two architectures share the world (gfx1100 and gfx1201), so each rank runs its own card's kernels.

No peer-to-peer path between cards: every all-reduce crosses PCIe into pinned host memory and back.

This is a variant of [qwen27b-tp3-q8](qwen27b-tp3-q8.md); it differs in `models.qwen27b.max-model-len`, `models.qwen27b.rope-scaling`, `models.qwen27b.prefill-governor`, `models.qwen27b.prefill-interleave`, `models.qwen27b.max-num-batched-tokens`.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1, 2]` |
| `server.kernels` | `libr4d-bc,libr3d-bc,libr4d,libgeneric_gfx11,libgeneric,libr3d,libref` |
| `model` | `qwen3.8-27b-iq8r-dflash.rad` |
| `tp` | `3` |
| `tp-wire` | `exact` |
| `max-model-len` | `819200` |
| `max-num-seqs` | `8` |
| `max-num-batched-tokens` | `2048` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `bf16_i8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `ngram-placement` | `disk` |
| `num-speculative-tokens` | `7` |
| `draft-short-from` | `2` |
| `checkpoint-draft-window` | `true` |
| `kv-cache-method` | `overlap` |
| `prefix-cache-early-publish` | `true` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `yarn:4` |
| `p2p` | `off` |
| `pipelined-prefill` | `on` |
| `pipelined-prefill-min-rows` | `256` |
| `prefill-governor` | `kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000` |
| `prefill-interleave` | `2` |
| `tp-ownership` | `kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12` |
| `x-bigcherry.ranks` | `gfx1100 x 2, gfx1201 x 1` |
| `x-bigcherry.memory` | `host-pool-mib 0, host-kv-mib auto` |
| `x-bigcherry.tuning` | `tune-pin all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1` |
| `x-bigcherry.variant-of` | `qwen27b-tp3-q8` |
| `x-bigcherry.differs` | `models.qwen27b.max-model-len, models.qwen27b.rope-scaling, models.qwen27b.prefill-governor, models.qwen27b.prefill-interleave, models.qwen27b.max-num-batched-tokens` |
| `x-bigcherry.recommended` | `true` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| `libr3d-bc` override rows for gfx1100 | BigCherry addition | [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| Every rank verifies rank 0's draft tokens | BigCherry addition | [rad0028](../../../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md), [Speculative decoding](../../FEATURES.md#speculative-decoding) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| bf16-key / int8-value KV cache (`bf16_i8`) | BigCherry addition | [rad0050](../../../../../../engines/radiance/patches/rad0050_b16_kv_runtime_contract/SUMMARY.md), [rad0051](../../../../../../engines/radiance/patches/rad0051_b16_kv_kernels/SUMMARY.md), [rad0052](../../../../../../engines/radiance/patches/rad0052_b16_kv_geometries/SUMMARY.md), [Memory management](../../FEATURES.md#memory-management) |
| Engine ranks of two GPU architectures in one tensor-parallel world (per-rank kernel selection, shared rendezvous, explicit rank architecture) | BigCherry addition | [rad0016](../../../../../../engines/radiance/patches/rad0016_vtp14_rank_code_selection/SUMMARY.md), [rad0017](../../../../../../engines/radiance/patches/rad0017_vtp14_n3_shared_rendezvous/SUMMARY.md), [rad0098](../../../../../../engines/radiance/patches/rad0098_explicit_rank_arch/SUMMARY.md), [Mixed-generation GPUs](../../FEATURES.md#mixed-generation-gpus) |
| Uneven per-rank split (`tp-ownership`) and each rank's own VRAM split | BigCherry addition | [rad0018](../../../../../../engines/radiance/patches/rad0018_vtp14_n2_tp_ownership/SUMMARY.md), [rad0019](../../../../../../engines/radiance/patches/rad0019_vtp14_n2_tp_ownership_fp8/SUMMARY.md), [rad0029](../../../../../../engines/radiance/patches/rad0029_rank_own_split/SUMMARY.md), [Distributed inference](../../FEATURES.md#distributed-inference) |
| Pipelined prefill on three ranks and on an int8 trunk, from 256 rows (`pipelined-prefill`) | BigCherry addition | [rad0020](../../../../../../engines/radiance/patches/rad0020_vtp14_tp3_pipelined_prefill/SUMMARY.md), [rad0025](../../../../../../engines/radiance/patches/rad0025_multiseq_pipelined_prefill/SUMMARY.md), [rad0026](../../../../../../engines/radiance/patches/rad0026_mixed_pipelined_prefill/SUMMARY.md), [rad0027](../../../../../../engines/radiance/patches/rad0027_mixed_one_pipelined_prefill/SUMMARY.md), [rad0030](../../../../../../engines/radiance/patches/rad0030_int8_pipelined_prefill/SUMMARY.md), [Prompt processing](../../FEATURES.md#prompt-processing) |
| Link-weighted three-rank two-shot all-reduce (`x-bigcherry.tuning.tune-pin`) | BigCherry addition | [rad0021](../../../../../../engines/radiance/patches/rad0021_vtp14_weighted_twoshot_3rank/SUMMARY.md), [rad0024](../../../../../../engines/radiance/patches/rad0024_ts3_decode/SUMMARY.md), [rad0032](../../../../../../engines/radiance/patches/rad0032_ts3_duplex/SUMMARY.md), [rad0033](../../../../../../engines/radiance/patches/rad0033_ts3_once/SUMMARY.md) |
| Prefill governor (`prefill-governor`) | BigCherry addition | [rad0036](../../../../../../engines/radiance/patches/rad0036_prefill_governor/SUMMARY.md), [Concurrent requests](../../FEATURES.md#concurrent-requests) |
| Host KV tier size derived by bc-serve (`host-kv-mib: auto`, 1.5 x the VRAM KV) | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [Automatic host KV tier](../../../../../../engines/radiance/configs/README.md#automatic-host-kv-tier) |
| Host KV tier copy kernels chosen per rank on a two-architecture world | BigCherry addition | [rad0076](../../../../../../engines/radiance/patches/rad0076_tier_kernels_per_rank/SUMMARY.md) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../engines/radiance/configs/README.md) |
| Host KV tier cache method `overlap` (`kv-cache-method`) | BigCherry addition | [rad0082](../../../../../../engines/radiance/patches/rad0082_kv_cache_method/SUMMARY.md) |
| Early prefix publication (`prefix-cache-early-publish`) | BigCherry addition | [rad0083](../../../../../../engines/radiance/patches/rad0083_prefix_early_publish/SUMMARY.md) |
| Upstream kernel libraries used unchanged: `libr4d`, `libgeneric_gfx11`, `libgeneric`, `libr3d`, `libref` (`libgeneric_gfx11` is `libgeneric` built unchanged for gfx1100) | Stock | [libr3d](../../../../../../engines/radiance/components/libr3d/README.md), [libgeneric-gfx11](../../../../../../engines/radiance/components/libgeneric-gfx11/README.md) |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| Checkpoint slots, with the drafter's window (`checkpoint-draft-window`) | Stock | native Radiance option |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |
| All-reduce through host memory (`p2p: "off"`, `tp-wire`) | Stock | native Radiance option |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Not measured on the current release.

Earlier records (older releases or other settings; not current-release results): [draft depth 7 against 3, 2060.8.2](../../../../../evidence/2026-12-09-eng18-switch/README.md); [prefill governor](../../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md); [drafter window in checkpoints, 2030.12.0](../../../../../evidence/2026-11-29-rsc21-draft-window-long/README.md).

Deeper metrics: [Qwen3.8-27B metrics](../metrics/qwen3.8-27b.md). Configured context and sessions are limits, not measured capacity.
