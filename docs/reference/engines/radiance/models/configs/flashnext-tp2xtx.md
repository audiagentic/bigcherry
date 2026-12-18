# flashnext-tp2xtx

Flash-Next tensor-parallel on the two 7900 XTX; the R9700 (head) and the RX 6900 XT (tail) as helpers with the combine; 8 sessions of up to 131,072 tokens. Model: [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md). Source: [`engines/radiance/configs/flashnext-tp2xtx.yaml`](../../../../../../engines/radiance/configs/flashnext-tp2xtx.yaml).

![flashnext-tp2xtx: which GPU does what, and what lives in host memory](../images/flashnext-tp2xtx.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 0 of 2; Even share of every layer's trunk (48 layers); KV cache in VRAM: fp8 (E4M3 rows, rad0049); 8 sessions x 131,072 tokens; Experts no helper owns, as VRAM allows after the KV cache; Hands routed rows to the helpers and waits for them (rad0002, libr3moe); MTP drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): Engine · tensor-parallel rank 1 of 2; Even share of every layer's trunk (48 layers); KV cache in VRAM: fp8 (E4M3 rows, rad0049); 8 sessions x 131,072 tokens; Experts no helper owns, as VRAM allows after the KV cache; Hands routed rows to the helpers and waits for them (rad0002, libr3moe); MTP drafter in the container: 3 draft tokens; Verifies rank 0's draft tokens (rad0028). gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): MoE expert helper · head group (hottest experts); r3_moe_worker process: owns whole experts and computes their rows; Hottest experts by the bundled heat ranking flashnext-mixed.hot-first; Expert budget derived from the card's VRAM; GEMM rows for this card: library not named in the config; Helper-row combine on. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): MoE expert helper · tail group (coldest experts); r3_moe_worker process: owns whole experts and computes their rows; Coldest experts; full derived budget (no tail calibration record for this layout); Routed-expert W4 rows from libr2d-bc; Helper-row combine on. Host RAM: Hand-off mailbox in pinned host memory with GPU-side signals; Expert heat histogram every 1 s; All-reduce through pinned host memory: p2p off, tp-wire exact; Engine host pool: experts no card holds (placement expert_tiered); Host pool authored: 2,048 MiB (x-bigcherry.memory); Host KV tier: memory plan default (not authored); n-gram table: placement auto (not set in this config); Checkpoints every 4,096 tokens. No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe. Container qwen3.8-next-flash-hcbf16: W4NL64 experts with E4M3 activations and an int8 trunk.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The two RX 7900 XTX cards are the engine, a tensor-parallel pair with an even split of the trunk; they keep the KV cache and the experts that fit. The routed experts are spread over helper processes: the R9700 holds the hottest experts (head group); the RX 6900 XT holds the coldest experts (tail group). Rows and results pass through a mailbox in pinned host memory.

No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe.

Container qwen3.8-next-flash-hcbf16: W4NL64 experts with E4M3 activations and an int8 trunk.

This is a variant of [flashnext-tp2xtx-r9700](flashnext-tp2xtx-r9700.md); it differs in `models.flashnext.max-model-len`, `models.flashnext.max-num-seqs`, `x-bigcherry.helper.combine`, `x-bigcherry.helpers`, `x-bigcherry.memory.host-pool-mib`.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0, 1]` |
| `server.kernels` | `libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libr3moe,libref` |
| `model` | `qwen3.8-next-flash-hcbf16.rad` |
| `tp` | `2` |
| `tp-wire` | `exact` |
| `max-model-len` | `131072` |
| `max-num-seqs` | `8` |
| `max-num-batched-tokens` | `2048` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `fp8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `num-speculative-tokens` | `3` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `none` |
| `p2p` | `off` |
| `x-bigcherry.ranks` | `gfx1100 x 2` |
| `x-bigcherry.helpers` | `gfx1201 x 1 (head); gfx1030 x 1 (tail)` |
| `x-bigcherry.handoff` | `heat @bundle/heat/flashnext-mixed.hot-first, heat-form hot-first, histogram-period-s 1` |
| `x-bigcherry.helper` | `combine true` |
| `x-bigcherry.memory` | `host-pool-mib 2048` |
| `x-bigcherry.variant-of` | `flashnext-tp2xtx-r9700` |
| `x-bigcherry.differs` | `models.flashnext.max-model-len, models.flashnext.max-num-seqs, x-bigcherry.helper.combine, x-bigcherry.helpers, x-bigcherry.memory.host-pool-mib` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| Flash-Next E4M3 (fp8) KV attention rows and architecture admission | BigCherry addition | [rad0049](../../../../../../engines/radiance/patches/rad0049_qwen4exp_e4m3_kv/SUMMARY.md) |
| Remote MoE expert hand-off to helper processes (`r3_moe_worker`, pinned-host mailbox) | BigCherry addition | [rad0002](../../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md), [Distributed inference](../../FEATURES.md#distributed-inference) |
| `libr3moe` engine-side hand-off plugin | BigCherry addition | [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md) |
| Helper cards of another GPU generation than the engine | BigCherry addition | [Mixed-generation GPUs](../../FEATURES.md#mixed-generation-gpus), [GPU layouts](../../LAYOUTS.md) |
| Hot-first expert heat file shipped in the bundle (`x-bigcherry.handoff.heat`) | BigCherry addition | [releases](../../../../build/RELEASES.md) |
| Helper-row combine (`x-bigcherry.helper.combine`) | BigCherry addition | [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md) |
| Host pool or KV tier authored in `x-bigcherry.memory` | BigCherry addition | [config schema](../../../../../../engines/radiance/configs/README.md) |
| `libr3d-bc` override rows for gfx1100 | BigCherry addition | [libr3d-bc](../../../../../../engines/radiance/components/libr3d-bc/README.md) |
| Every rank verifies rank 0's draft tokens | BigCherry addition | [rad0028](../../../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md), [Speculative decoding](../../FEATURES.md#speculative-decoding) |
| `libr2d-bc` routed-expert rows on the RX 6900 XT helper | BigCherry addition | [libr2d-bc](../../../../../../engines/radiance/components/libr2d-bc/README.md) |
| Upstream kernel libraries used unchanged: `libgeneric_gfx11`, `libgeneric`, `libr3d`, `libref` (`libgeneric_gfx11` is `libgeneric` built unchanged for gfx1100) | Stock | [libr3d](../../../../../../engines/radiance/components/libr3d/README.md), [libgeneric-gfx11](../../../../../../engines/radiance/components/libgeneric-gfx11/README.md) |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |
| Tensor parallelism with an even split; all-reduce through host memory (`p2p: "off"`, `tp-wire`) | Stock | native Radiance option |
| GEMM rows the helper process runs on its card (the library is not named in the config) | Unclassified | not established in the repository |
| The `hcbf16` container (stored under `radiance/bigcherry/`; how it was built is not documented here) | Unclassified | not established in the repository |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Not measured on the current release.

Deeper metrics: [Qwen3.8-Flash-Next metrics](../metrics/qwen3.8-flash-next.md). Configured context and sessions are limits, not measured capacity.
