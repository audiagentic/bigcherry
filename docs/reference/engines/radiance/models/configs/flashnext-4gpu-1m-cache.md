# flashnext-4gpu-1m-cache

flashnext-4gpu with a stated cache of 1,048,576 tokens, room for two full-length sessions. A test layout: production states no cache size and lets the cache take what the experts leave. Model: [Qwen3.8-Flash-Next](../qwen3.8-flash-next.md). Source: [`layouts/radiance/test/flashnext-4gpu-1m-cache.yaml`](../../../../../../layouts/radiance/test/flashnext-4gpu-1m-cache.yaml).

## Layout

The cards do the same work as in [flashnext-4gpu](flashnext-4gpu.md), which has the diagram. One setting differs, with one consequence:

- `kv-cache-tokens` is 1,048,576. In production the cache came to 941,800 tokens with the same planner.
- The RX 6900 XT takes the 600 experts that the R9700 gives up for the larger cache. flashnext-4gpu limits this card to a measured share of its memory; this layout has no such limit.

The image encoder stays on the R9700.

## Settings

From the shipped YAML (comments omitted; the file holds the evidence for each value).

| Key | Value |
| --- | --- |
| `cards` | `[0]` |
| `server.kernels` | `libr4d-bc,libr4d,libr3moe,spechub,libref` |
| `model` | `qwen3.8-next-flash-fp8-iq4r-moe.rad` |
| `tp` | `1` |
| `max-model-len` | not stated: the model's maximum (with YaRN where the model has it), or what the cache holds |
| `max-num-seqs` | `8` |
| `kv-cache-tokens` | `1048576` |
| `max-num-batched-tokens` | `2048` |
| `checkpoint-interval` | `4096` |
| `placement` | `expert_tiered` |
| `kv-cache-dtype` | `i8` |
| `reasoning-effort-map` | `high=xhigh,max=xhigh` |
| `num-speculative-tokens` | `4` |
| `draft-verify` | `traversal` |
| `draft-depth` | `adaptive` |
| `draft-depth-load` | `on` |
| `prefix-resume` | `nearest` |
| `rope-scaling` | `yarn:2` |
| `prefill-interleave` | `0` |
| `x-bigcherry.ranks` | `gfx1201 x 1` |
| `x-bigcherry.helpers` | `gfx1100 x all (head); gfx1030 x 1 (tail)` |
| `x-bigcherry.min-release` | `2140.2.0` |
| `x-bigcherry.variant-of` | `flashnext-4gpu` |
| `x-bigcherry.differs` | `models.flashnext.kv-cache-tokens, x-bigcherry.min-release` |
| `x-bigcherry.handoff` | `heat @layouts/heat/flashnext-rum57.hot-first, heat-form hot-first, histogram-period-s 1, small-lanes 5, 32` |
| `x-bigcherry.helper` | `combine true` |

## Stock and BigCherry parts

| Part | Origin | Reference |
| --- | --- | --- |
| Managed start: sealed admission, derived host sizes and rank devices (`bc-serve`) | BigCherry addition | [rad0070](../../../../../../engines/radiance/patches/rad0070_managed_native_entry/SUMMARY.md), [serving](../../../../../../engines/radiance/components/serving/README.md), [Simplified setup](../../FEATURES.md#simplified-setup) |
| Power profile control (this config names none, so the site `default` profile applies) | BigCherry addition | [Power profile](../../../../../../layouts/radiance/README.md#power-profile) |
| `libr4d-bc` override rows (IQR kernels, FP8 activation quantiser) | BigCherry addition | [libr4d-bc](../../../../../../engines/radiance/components/libr4d-bc/README.md), [Model compression](../../FEATURES.md#model-compression) |
| Remote MoE expert hand-off to helper processes (`r3_moe_worker`, pinned-host mailbox) | BigCherry addition | [rad0002](../../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [moe-remote](../../../../../../engines/radiance/components/moe-remote/README.md), [Distributed inference](../../FEATURES.md#distributed-inference) |
| `libr3moe` engine-side hand-off plugin | BigCherry addition | [libr3moe](../../../../../../engines/radiance/components/libr3moe/README.md) |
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
| Scheduler and cache options (`max-num-batched-tokens`, `checkpoint-interval`, `prefix-resume`, `prefill-interleave`) | Stock | native Radiance option |
| GEMM rows the helper process runs on its card (the library is not named in the config) | Unclassified | not established in the repository |

The full patch and component list is in the [catalogue](../../ENHANCEMENTS.md).

## Memory

With the shipped cache of 524,288 tokens and `yarn:2`, from a start on bc-radiance 2121.2.0
([session limits](../../../../../evidence/2026-12-24-session-limits/README.md#starts-at-524288-with-yarn2)):

| Where | Held |
| --- | --- |
| R9700 KV cache | 8.68 GiB |
| R9700 experts | 13.43 GiB |
| Engine host pool | 12.94 GiB |

What each helper holds was recorded only with the earlier 1,048,576-token cache: 9,028 and 8,980 experts on the two
RX 7900 XTX cards, 1,354 on the RX 6900 XT.

## Performance

Against flashnext-4gpu, 30 December 2026, means of two starts each. 77 MiB of experts were still in host memory in this run.

| | flashnext-4gpu | This layout |
| --- | ---: | ---: |
| Cache, tokens | 941,800 | 1,048,588 |
| Prompt of 24,338 tokens | 6.41 s | 6.51 s |
| 1 client, easy / real text, ms a step | 18.66 / 18.04 | 19.04 / 18.19 |
| 8 clients, easy / real text, tokens/s | 435 / 439 | 429 / 421 |
| First token with an image | 0.526 s | 0.549 s |

The runs stated 8,340 MiB for the RX 6900 XT, more than the 600 experts need; this layout states nothing. Since release 2140.2.0 every expert is on a card ([start record](../../../../../evidence/2026-12-30-rsc72-expert-placement/README.md)). The speed has not been measured again since.
