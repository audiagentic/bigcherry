# Qwen4-35B-A3B

A mixture-of-experts model (256 routed experts a layer) with a DFlash2 drafter and a built-in n-gram embedding table
in its containers. Production is the IQ8R container tensor-parallel on two RX 7900 XTX cards and one Radeon AI PRO R9700.
The IQ4R-V4 container on the same two cards or on one Radeon AI PRO R9700 is a test layout. Two IQ8R layouts with helper
cards are [tests](../../../../../layouts/radiance/test/README.md) too: they are slower than the two XTX alone ([record](../../../../evidence/2026-12-23-qwen4-helper-layouts/README.md)). See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

![Qwen4-35B-A3B: what each card holds and how one step flows](images/qwen4-tp3-iq8r.svg)

## Features enabled

The production layout [qwen4-tp3-iq8r](../../../../../layouts/radiance/production/qwen4-tp3-iq8r.yaml), as of 30 December 2026. What each feature does across models, and its proof, is in [features](../BIGCHERRY_FEATURES.md); key defaults are in [settings](../SETTINGS.md). This says what is switched on, not that each was measured on this model.

| Feature | What it does here |
| --- | --- |
| Three cards (`tp: 3`, exact): two RX 7900 XTX and one R9700 | whole experts 86, 86 and 84 a layer (`expert-split`); the cache is on the two XTX; the RX 6900 XT is not used |
| `expert_tiered` placement | every expert is on a card; none is read from host memory |
| Exchange setting (`tune-pin`) | shorter cold prompts on the three-card exchange |
| Exact draft rescoring ([rad0153](../../../../../engines/radiance/patches/rad0153_rsc69_draft_vocab_spans/SUMMARY.md)) | keeps the drafter's acceptance on three unequal vocabulary shards |
| All-reduce without peer access (`p2p: off`) | collectives go through host memory |
| DFlash2 drafting, 3 tokens | the head is kept on repeated text (`draft-hybrid: off`) |
| Drafter window in checkpoints | a prefix hit restores it instead of reading the prompt again for it |
| N-gram embedding table in host RAM | frees VRAM |
| Qwen4 device tables | automatic; the tables stay on the card |
| INT8 KV cache, about 1.4 million tokens | the engine gives the cache what the experts leave; 8 sessions share it |
| RAM cache, `overlap`, size `auto` | conversations that leave VRAM return without being read again |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; from release 2130.8.0) |
| Nearest prefix resume | a prefix hit resumes at the nearest checkpoint |
| Reasoning effort map | `high` and `max` requests run as `xhigh` |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: helper cards (they make this model slower), draft depth 4 (not possible: this drafter takes 1, 3, 7 or 15), the `copy-all` cache method, early prefix publication, the prefill governor and the RAM cache integrity check.

## Performance

The current published bundle is [2140.9.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.9.2) (2 January 2027), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Earlier results remain in the [release evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

<details>
<summary>Historical release-test record (not current-release measurements)</summary>

<!-- generated:release -->
Not measured yet with today's settings.
<!-- /generated -->

</details>

The [three-card scheduling study](../../../../evidence/2026-12-30-integrated-qwen/README.md) used 2140.7.1 and separate controlled settings; it is not current-release qualification.

See [detailed metrics](metrics/qwen4-35b-a3b.md). The packed GQA8 cache on R9700 remains separate from this INT8 layout; see the [patch detail](../../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md).

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Container | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | R9700 (TP1) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Adaptive draft window over a block of 7; stock kernels only |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | two XTX (TP2) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Experts width-sharded |
| [qwen4-tp3-iq8r](configs/qwen4-tp3-iq8r.md) | two XTX + R9700 (TP3) | IQ8R + DFlash2 | 1,048,576 x 8 (about 1,395,000) | int8 | Production; whole experts 86/86/84, none in host memory; beyond 1,048,576 stretched |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
