# Radiance models

The models BigCherry documents for Radiance. This page is the one place for context lengths; each model page covers its
performance and configs. For what BigCherry adds over upstream Radiance, feature by feature, see
[features](../BIGCHERRY_FEATURES.md).

| Model | Native length | Longest shipped config | Extended length and how it is reached |
| --- | ---: | ---: | --- |
| [Qwen3.8-27B](qwen3.8-27b.md) | 262,144 [1] | the whole cache x 8 [13] | the whole cache, with static YaRN, `rope-scaling: yarn:4` [2] |
| [Qwen3.8-Flash-Next](qwen3.8-flash-next.md) | 262,144 [5] | 524,288 x 8 [14] | The shipped configs set `rope-scaling: yarn:2` [6]. The publisher describes static YaRN, factor 4, up to 1,000,000, and warns it can affect short texts [5] |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) | 1,048,576 [8] | 1,048,576 x 8 [14] | No scaling needed [8] |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) | 1,048,576 [8] | 1,048,576 x 8 [13] | 16/8 KV on three cards. No scaling needed [8] |
| [NemoChonk Nano 95B-A7B](nemochonk-nano-95b-a7b.md) | 1,048,576 [8] | 1,048,576 x 8 [14] | No scaling. Eight sessions share a 16/8 KV cache with all experts on the cards [15]. Earlier releases used a smaller cache; see [15]. |
| [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md) | 262,144 [8] | none shipped | `rope-scaling` is the Radiance setting [6] |

The current published bundle is [2140.9.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.9.2) (2 January 2027), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Earlier results remain in the [release evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

<details>
<summary>Historical release-test record (not current-release measurements)</summary>

Quick decode is a 128-token completion timed at the client.
Eight-request throughput is aggregate client output.
The test does not check output quality or how many full-length sessions run at once.

<!-- generated:sizes -->
Production layouts in the release test of 2140.5.0. Eight sessions share the cache.

| Model | Shared KV cache (tokens) | Longest session (tokens) |
| --- | ---: | ---: |
| [Qwen3.8-27B](qwen3.8-27b.md) | 931,504 | 931,504 |
| [Qwen3.8-Flash-Next](qwen3.8-flash-next.md) | not measured | not measured |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) | not measured | not measured |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) | 2,499,040 | 1,048,576 |
| [NemoChonk Nano 95B-A7B](nemochonk-nano-95b-a7b.md) | 2,674,912 | 1,048,576 |
<!-- /generated -->

</details>

The configured limits describe shipped settings; earlier resolved automatic limits are historical. Exact-release long-context and simultaneous-session capacity are not verified. Earlier retrieval tests and upstream checks are linked in the sources below; these are not current-release qualification.

No shipped config states a length: one session can use the model's maximum or the whole cache, whichever is smaller.
Every config allows 8 sessions. They share one cache, so they cannot all be that long at once, and a long window does not
mean the model stays accurate. Retrieval checks show that planted facts were found, not that reasoning at depth holds.
Where experts and cache share a card, the longer limit leaves fewer experts on the card; the figures for each layout are
in [14].

The [candidate configs](../../../../../layouts/radiance/test/) are not shipped and are not listed here.

## Sources

1. `max_position_embeddings` in the model's published `config.json` and in the served `.rad` header.
2. The shipped [configs](../../../../../layouts/radiance/README.md) (`max-model-len`, `max-num-seqs`, `rope-scaling`).
3. [819,200-token sessions](../../../../evidence/2026-12-20-long-context-800k/README.md).
4. [Long-context retrieval, 27B](../../../../evidence/2026-12-03-long-context-retrieval/README.md).
5. The publisher's Flash-Next model card ("Context Length" and "Processing Ultra-Long Texts").
6. `docs/YARN.md` in upstream Radiance 2.11.0.
7. [Needle retrieval, KV formats](../../../../evidence/2026-11-19-eng06-bf16i8/README.md#needle-retrieval).
8. `text_config.max_position_embeddings` in the served `.rad` header, with `rope_type` `default`.
9. [Qwen4 context shapes](../../../../evidence/2026-12-14-qwen4-tp2-xtx-contexts/README.md).
10. [GLM10](../../../../planning/completed/run-glimmer-tp3/GLM10.md), 2026-12-21 reading.
11. [Exact native window check](../../../../evidence/2026-12-21-glm11-exact-native-window/README.md).
12. [Flash-Next long-context retrieval with YaRN](../../../../evidence/2026-12-22-flashnext-yarn4-retrieval/README.md).
13. [Maximum context, card starts and depth checks](../../../../evidence/2026-12-23-max-context-card-checks/README.md): one prompt a layout.
14. [Session limits, resident experts and host pool by layout](../../../../evidence/2026-12-24-session-limits/README.md).
15. [Experts first on unequal ranks](../../../../evidence/2026-12-27-nck27/README.md).
