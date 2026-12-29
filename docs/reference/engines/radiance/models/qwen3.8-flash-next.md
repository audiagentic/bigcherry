# Qwen3.8-Flash-Next

A mixture-of-experts model with 48 layers and a built-in MTP drafter. The standard container keeps an FP8 trunk with
IQ4R routed experts; the tensor-parallel configs use the `hcbf16` container (W4NL64 experts, int8 trunk). The
recommended config, [flashnext-4gpu](configs/flashnext-4gpu.md), runs the engine on a Radeon AI PRO R9700 and spreads
the routed experts over remote helper processes on two RX 7900 XTX cards (the hottest experts) and an RX 6900 XT (a
share of the coldest). See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Features enabled

The production layout [flashnext-4gpu](../../../../../layouts/radiance/production/flashnext-4gpu.yaml), as of 29 December 2026. What each feature does across models, and its proof, is in [features](features.md); key defaults are in [settings](../SETTINGS.md). This says what is switched on, not that each was measured on this model.

| Feature | What it does here |
| --- | --- |
| Engine on the R9700 (`tp: 1`) | the trunk, the KV cache and as many experts as fit run on one card; no split between engine ranks |
| Remote expert helpers | two RX 7900 XTX take the hottest of the other experts (head), one RX 6900 XT a share of the coldest (tail) |
| Helper combine | helpers return one summed result |
| Two hand-off lanes (`small-lanes: [5, 32]`), queued ahead | small expert launches wait less on the helpers |
| Heat seed (`flashnext-rum57.hot-first`) | a ranking learned from earlier traffic places the busiest experts first |
| `expert_tiered` placement | experts that do not fit a card stay in host memory |
| MTP drafting, up to 4 tokens | adaptive depth that also counts load (`draft-depth: adaptive`, `draft-depth-load: on`), verified by traversal |
| INT8 KV cache, 524,288 tokens | one full-length session's worth, shared by 8 sessions; the rest of VRAM goes to experts |
| Static YaRN (`yarn:2`) | context up to 524,288 tokens |
| RAM cache, `copy-all`, default size | conversations that leave VRAM return without being read again; the larger of 12,288 MiB and `auto` |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; in current source since 29 December) |
| Nearest prefix resume | a prefix hit resumes at the nearest checkpoint (every 4,096 tokens) and may re-read less |
| `prefill-interleave: 0` | a waiting prompt is read without decode steps between its chunks |
| Reasoning effort map | `high` and `max` requests run as `xhigh` |
| Our kernels | `libr4d-bc`, `libr4d`, `libr3moe`, `spechub`, `libref` |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: live expert moves (`live-moves`), learned placement, the RAM cache integrity check (`kv-tier-verify`), the `overlap` cache method and early prefix publication.

## Performance

Published bundle [2140.0.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.0.0), 29 December 2026; upstream Radiance 2.14.0 (`9de96b5faed138c869a36611e8f269d229454c4c`). The [release measurements](../../../../evidence/2026-11-24-gate-e-runs/README.md) record Gate E passing on five production presets at layout revision `828949657`. Layouts are separate from the runtime; later layout changes are not covered.

These figures were measured with the earlier cache setting (a fixed 524,288 tokens). The production layout now lets the cache take what the experts leave; its figures are still to be measured.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| flashnext-4gpu | 191.6 | 3297 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 141.1 | 391.6 | 162.3 | 413.0 | 2.21 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

## Production changes of 29 December 2026

The production layout uses adaptive drafting up to four tokens, two helper lanes (5 and 32 rows) and a learned expert ranking. Earlier comparisons and quality limitations are retained in [drafting evidence](../../../../evidence/ENG22-law/README.md), [helper lane evidence](../../../../evidence/2026-12-26-rsc56-step-b/README.md) and [expert ranking evidence](../../../../evidence/RUM57/README.md). They are not current-release comparisons. See [detailed metrics](metrics/qwen3.8-flash-next.md).

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Engine | Helpers | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [flashnext-4gpu](configs/flashnext-4gpu.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail, 25% share) | 524,288 x 8 (524,288) | i8 | Recommended; helper-row combine |
| [flashnext-4gpu-bf16i8](configs/flashnext-4gpu-bf16i8.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | bf16 keys / int8 values | Cache-format variant |
| [flashnext-2xtx](configs/flashnext-2xtx.md) | R9700 (TP1) | XTX pair (head) | 524,288 x 8 (524,288) | i8 | Three cards |
| [flashnext-2xtx-combine](configs/flashnext-2xtx-combine.md) | R9700 (TP1) | XTX pair (head) | 524,288 x 8 (524,288) | i8 | With the helper-row combine |
| [flashnext-2xtx-rdna2-head](configs/flashnext-2xtx-rdna2-head.md) | R9700 (TP1) | XTX pair (head, share 5), RX 6900 XT (head, share 1) | 524,288 x 8 (524,288) | i8 | RX 6900 XT takes a few hot experts |
| [flashnext-2xtx-rdna2-tail](configs/flashnext-2xtx-rdna2-tail.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | No combine |
| [flashnext-2xtx-rdna2-tail-combine](configs/flashnext-2xtx-rdna2-tail-combine.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | flashnext-4gpu's settings, full tail budget |
| [flashnext-tp2xtx](configs/flashnext-tp2xtx.md) | XTX pair (TP2) | R9700 (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | `hcbf16` container |
| [flashnext-tp2xtx-r9700](configs/flashnext-tp2xtx-r9700.md) | XTX pair (TP2) | R9700 (head) | 524,288 x 8 (524,288) | i8 | `hcbf16` container |
| [flashnext-r9700](configs/flashnext-r9700.md) | R9700 (TP1) | none | 524,288 x 8 (524,288) | i8 | Experts tiered to host memory, n-gram table on disk |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.

## Radiance 2.14.0 candidate

The [stock-power comparison](../../../../evidence/2026-12-29-rum79-radiance-2140/window.md) measured 19.38 and 63.09 ms per decode step on easy prompts at one and eight clients. Real prompts took 18.88 and 42.77 ms per step. The cold long prompt reached its first response in 2.052 s. Gate E will replace these candidate figures after release.
