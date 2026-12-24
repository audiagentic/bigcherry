# flashnext-4gpu

All four cards: the R9700 engine, the XTX pair (head) and the RX 6900 XT (tail) as helpers, with the combine. Model: [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md). Source: [`engines/radiance/configs/flashnext-4gpu.yaml`](../../../../../../engines/radiance/configs/flashnext-4gpu.yaml).

![flashnext-4gpu: which GPU does what, and what lives in host memory](../images/flashnext-4gpu.svg)

Text alternative: gpu0 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): MoE expert helper · head group (hottest experts); r3_moe_worker process: owns whole experts and computes their rows; Hottest experts by the bundled heat ranking flashnext-mixed.hot-first; Expert budget derived from the card's VRAM; GEMM rows for this card: library not named in the config; Helper-row combine on. gpu1 Radeon RX 7900 XTX (gfx1100 (RDNA3), 24 GB VRAM): MoE expert helper · head group (hottest experts); r3_moe_worker process: owns whole experts and computes their rows; Hottest experts by the bundled heat ranking flashnext-mixed.hot-first; Expert budget derived from the card's VRAM; GEMM rows for this card: library not named in the config; Helper-row combine on. gpu2 Radeon AI PRO R9700 (gfx1201 (RDNA4), 32 GB VRAM): Engine · single rank (tp 1); Trunk of all 48 layers: attention, delta-net, router and shared parts; KV cache in VRAM: i8; 8 sessions, max 524,288 tokens; Experts no helper owns, as VRAM allows after the KV cache (6.04 GiB at the card start of 2026-12-23); Hands each layer's routed rows to the helpers and waits for them (rad0002, libr3moe); MTP drafter in the container: 3 draft tokens. gpu3 Radeon RX 6900 XT (gfx1030 (RDNA2), 16 GB VRAM): MoE expert helper · tail group (coldest experts); r3_moe_worker process: owns whole experts and computes their rows; Coldest experts; owns 25% of its derived budget (calibration seed). It holds 1,354 experts, 3.20 GiB, of its 3.74 GiB budget (2110.13.0); 100% is not measured with i8; Routed-expert W4 rows from libr2d-bc; Helper-row combine on. Host RAM: Hand-off mailbox in pinned host memory with GPU-side signals; Expert heat histogram every 1 s; Engine host pool: experts no card holds (placement expert_tiered); Host pool size derived by bc-serve from the measured plan; Host KV tier: memory plan default (not authored); n-gram table: placement auto (not set in this config); Checkpoints every 4,096 tokens. No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe.

Blue items (S) are upstream Radiance features or kernels used unchanged; orange items (B) are BigCherry additions (a patch, a component, or a value BigCherry derives); grey dashed items (?) could not be classified from the repository.

## Layout

The R9700 is the only engine rank: it runs the trunk of all 48 layers (attention, delta-net, router and shared parts), keeps the KV cache, and keeps the experts that still fit in its VRAM. The routed experts are spread over helper cards, each running its own `r3_moe_worker` process: both RX 7900 XTX cards hold the hottest experts (head group); the RX 6900 XT holds the coldest experts (tail group). At every MoE layer the engine publishes the routed rows to a mailbox in pinned host memory, each helper computes the rows for the experts it owns and writes the result back, and the engine adds them. Experts that no card holds are served from the engine's host pool.

No peer-to-peer path between cards: each layer's routed rows go to the helpers, and their results come back, through pinned host memory over PCIe.

This is a variant of [flashnext-2xtx-rdna2-tail](flashnext-2xtx-rdna2-tail.md); it differs in `models.flashnext.prefill-interleave`, `x-bigcherry.handoff.heat`, `x-bigcherry.helper.combine`.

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
| `kv-cache-dtype` | `i8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `num-speculative-tokens` | `3` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `yarn:2` |
| `prefill-interleave` | `0` |
| `mixed-step-target-ms` | `0` |
| `x-bigcherry.ranks` | `gfx1201 x 1` |
| `x-bigcherry.helpers` | `gfx1100 x all (head); gfx1030 x 1 (tail)` |
| `x-bigcherry.handoff` | `heat @bundle/heat/flashnext-mixed.hot-first, heat-form hot-first, histogram-period-s 1` |
| `x-bigcherry.helper` | `combine true` |
| `x-bigcherry.variant-of` | `flashnext-2xtx-rdna2-tail` |
| `x-bigcherry.differs` | `models.flashnext.prefill-interleave, x-bigcherry.handoff.heat, x-bigcherry.helper.combine` |
| `x-bigcherry.recommended` | `true` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../engines/radiance/configs/README.md#power-profile) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| Remote MoE expert hand-off to helper processes (`r3_moe_worker`, pinned-host mailbox) | BigCherry addition | [rad0002](../../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md), [Distributed inference](../../FEATURES.md#distributed-inference) |
| `libr3moe` engine-side hand-off plugin | BigCherry addition | [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md) |
| Helper cards of another GPU generation than the engine | BigCherry addition | [Mixed-generation GPUs](../../FEATURES.md#mixed-generation-gpus), [GPU layouts](../../LAYOUTS.md) |
| Hot-first expert heat file shipped in the bundle (`x-bigcherry.handoff.heat`) | BigCherry addition | [releases](../../../../build/RELEASES.md) |
| Helper-row combine (`x-bigcherry.helper.combine`) | BigCherry addition | [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md) |
| `libr2d-bc` routed-expert rows on the RX 6900 XT helper | BigCherry addition | [libr2d-bc](../../../../../../engines/radiance/components/libr2d-bc/README.md) |
| Tail helper share from a calibration seed: 25% of its derived budget for `flashnext-4gpu` | BigCherry addition | [tail-share record](../../../../../evidence/2026-12-16-flashnext-tail-share/README.md), [design](../../../../../design/radiance-tail-budget-slice-20261216.md) |
| Host expert pool derived from the measured plan, counting only experts the engine cards cannot keep | BigCherry addition | [serving](../../../../../../engines/radiance/components/serving/README.md), [host-pool record](../../../../../evidence/2026-12-16-qwen4-iq4r-host-pool/README.md) |
| Upstream kernel libraries used unchanged: `libr4d`, `libref` | Stock | upstream Radiance libraries |
| Speculative drafter in the container and its depth options | Stock | native Radiance option |
| `placement: expert_tiered`: experts that do not fit VRAM are served from the host pool | Stock | native Radiance option |
| n-gram table placement (`ngram-placement`) | Stock | [native n-gram placement](../../ENHANCEMENTS.md) |
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`, `mixed-step-target-ms`) | Stock | native Radiance option |
| GEMM rows the helper process runs on its card (the library is not named in the config) | Unclassified | not established in the repository |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Memory

From the card start of 2026-12-23 on bc-radiance 2121.0.0 ([session limits](../../../../../evidence/2026-12-24-session-limits/README.md)),
with the i8 KV cache:

| Where | Held |
| --- | --- |
| R9700 KV cache | 15.64 GiB, 1,048,576 tokens |
| R9700 experts | 6.04 GiB (7.53 GiB of weights a rank stay in the host pool) |
| Each RX 7900 XTX helper | 9,028 and 8,980 experts, 21.31 and 21.20 GiB (budget 22.95 GiB each) |
| RX 6900 XT helper | 1,354 experts, 3.20 GiB (budget 3.74 GiB) |
| Engine host pool | 12,034 MiB |

## Performance

Release gate (Gate E) on bc-radiance 2090.27.5: decode 134.5 tok/s for one 128-token completion at temperature 0, and prefill about 3,749 tok/s for a prompt of about 1,000 tokens (one stream each). These are single-stream gate runs that check each release, not capacity measurements ([Gate E log](../../../../../evidence/2026-11-24-gate-e-runs/README.md)). Four-stream decode and longer prompts are not measured on the current release.

Earlier records (older releases or other settings; not current-release results): [tail helper share, 2090.25.0](../../../../../evidence/2026-12-16-flashnext-tail-share/README.md); [where a decode step goes, 2090.25.0](../../../../../evidence/2026-12-15-flashnext-step-split/README.md).

Deeper metrics: [Qwen3.8-Flash-Next metrics](../metrics/qwen3.8-flash-next.md). Configured context and sessions are limits, not measured capacity.

These figures are from a start at 1,048,576 cache tokens with `yarn:4`. The config now holds 524,288 tokens with `yarn:2`:
the cache is smaller and more experts fit on the cards. The new split has not been recorded here.
