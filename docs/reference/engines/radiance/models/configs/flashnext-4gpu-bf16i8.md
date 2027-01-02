# flashnext-4gpu-bf16i8

flashnext-4gpu with a bf16_i8 cache, which holds under one full-length session (not the default: i8 is). Model: [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md). Source: [`layouts/radiance/test/flashnext-4gpu-bf16i8.yaml`](../../../../../../layouts/radiance/test/flashnext-4gpu-bf16i8.yaml).

![flashnext-4gpu-bf16i8: which GPU does what, and what lives in host memory](../images/flashnext-4gpu-bf16i8.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): MoE expert helper · head group (hottest experts); helper thread in the engine: owns whole experts and computes their rows; Hottest experts by the bundled heat ranking flashnext-mixed.hot-first; Expert budget derived from the card's VRAM; GEMM rows for this card: library not named in the config; Helper-row combine on. gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): MoE expert helper · head group (hottest experts); helper thread in the engine: owns whole experts and computes their rows; Hottest experts by the bundled heat ranking flashnext-mixed.hot-first; Expert budget derived from the card's VRAM; GEMM rows for this card: library not named in the config; Helper-row combine on. gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): Engine · single rank (tp 1); Trunk of all 48 layers: attention, delta-net, router and shared parts; KV cache in VRAM: bf16 keys / int8 values; 8 sessions, max 524,288 tokens; Experts no helper owns, as VRAM allows after the KV cache; Hands each layer's routed rows to the helpers and waits for them (rad0002, libr3moe); MTP drafter in the container: 3 draft tokens. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): MoE expert helper · tail group (coldest experts); helper thread in the engine: owns whole experts and computes their rows; Coldest experts; full derived budget (no tail calibration record for this layout); Routed-expert W4 rows from libr2d-bc; Helper-row combine on. Host RAM: Hand-off mailbox in pinned host memory with GPU-side signals; Expert heat histogram every 1 s; Engine host pool: experts no card holds (placement expert_tiered); Host pool size derived by bc-serve from the measured plan; Host KV tier: memory plan default (not authored); n-gram table: placement auto (not set in this config); Checkpoints every 4,096 tokens. No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The R9700 is the only engine rank: it runs the trunk of all 48 layers (attention, delta-net, router and shared parts), keeps the KV cache, and keeps the experts that still fit in its VRAM. The routed experts are spread over helper cards, each served by its own thread inside the engine process (`helper.run: engine`): both RX 7900 XTX cards hold the hottest experts (head group); the RX 6900 XT holds the coldest experts (tail group). At every MoE layer the engine publishes the routed rows to a mailbox in pinned host memory, each helper computes the rows for the experts it owns and writes the result back, and the engine adds them. Experts that no card holds are served from the engine's host pool.

No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe.

This is a variant of [flashnext-4gpu](flashnext-4gpu.md); it differs in `models.flashnext.kv-cache-dtype`, `models.flashnext.kv-cache-tokens`.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0]` |
| `server.kernels` | `libr4d-bc,libr4d,libr3moe,libref` |
| `model` | `qwen3.8-next-flash-fp8-iq4r-moe.rad` |
| `tp` | `1` |
| `max-model-len` | not stated: the model's maximum (with YaRN where the model has it), or what the cache holds |
| `max-num-seqs` | `8` |
| `kv-cache-tokens` | `524288` |
| `max-num-batched-tokens` | `2048` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `bf16_i8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `num-speculative-tokens` | `3` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `yarn:2` |
| `prefill-interleave` | `0` |
| `x-bigcherry.ranks` | `gfx1201 x 1` |
| `x-bigcherry.helpers` | `gfx1100 x all (head); gfx1030 x 1 (tail)` |
| `x-bigcherry.min-release` | `2140.9.2` |
| `x-bigcherry.variant-of` | `flashnext-4gpu` |
| `x-bigcherry.differs` | `models.flashnext.kv-cache-tokens, models.flashnext.kv-cache-dtype, models.flashnext.draft-depth, models.flashnext.draft-depth-load, models.flashnext.draft-verify, models.flashnext.num-speculative-tokens, server.kernels, x-bigcherry.handoff.small-lanes, x-bigcherry.handoff.heat` |
| `x-bigcherry.handoff` | `heat @layouts/heat/flashnext-mixed.hot-first, heat-form hot-first, histogram-period-s 1, small-lanes 4, 32` |
| `x-bigcherry.helper` | `combine true, run engine` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../BIGCHERRY_FEATURES.md#serving-and-operations) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../layouts/radiance/README.md#power-profile) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../BIGCHERRY_FEATURES.md#kernels) |
| bf16-key / int8-value KV cache (`bf16_i8`) | BigCherry addition | [rad0056](../../../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md), [Memory management](../../BIGCHERRY_FEATURES.md#cache-and-sessions) |
| Remote MoE expert hand-off to helpers inside the engine (`libbc_expert_runners.so`, pinned-host mailbox) | BigCherry addition | [rad0002](../../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md), [Distributed inference](../../BIGCHERRY_FEATURES.md#experts-and-helpers) |
| `libr3moe` engine-side hand-off plugin | BigCherry addition | [libr3moe](../../../../../../engines/radiance/components/libr3moe/README.md) |
| Helper cards of another GPU generation than the engine | BigCherry addition | [Mixed-generation GPUs](../../BIGCHERRY_FEATURES.md#splitting-across-cards), [GPU layouts](../../LAYOUTS.md) |
| Hot-first expert heat file shipped in the bundle (`x-bigcherry.handoff.heat`) | BigCherry addition | [releases](../../../../build/RELEASES.md) |
| Helper-row combine (`x-bigcherry.helper.combine`) | BigCherry addition | [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md) |
| `libr2d-bc` routed-expert rows on the RX 6900 XT helper | BigCherry addition | [libr2d-bc](../../../../../../engines/radiance/components/libr2d-bc/README.md) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| Upstream kernel libraries used unchanged: `libr4d`, `libref` | Stock | upstream Radiance libraries |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`) | Stock | native Radiance option |
| GEMM rows the helper runs on its card (the library is not named in the config) | Unclassified | not established in the repository |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Performance

Not measured on the current release.

Deeper metrics: [Qwen3.8-Flash-Next metrics](../metrics/qwen3.8-flash-next.md). Configured context and sessions are limits, not measured capacity.
