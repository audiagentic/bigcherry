# Radiance models

The models BigCherry documents for Radiance. This page is the one place for context lengths; each model page covers its
performance and configs. For what BigCherry adds over upstream Radiance, feature by feature, see
[features](features.md).

| Model | Native length | Longest shipped config | Extended length and how it is reached | What has been tested |
| --- | ---: | ---: | --- | --- |
| [Qwen3.8-27B](qwen3.8-27b.md) | 262,144 [1] | 930,752 x 8 [13] | 930,752 with static YaRN, `rope-scaling: yarn:4` [2] | 5 of 5 planted keys at 910,842 input tokens (930,752, one prompt) [13] and at 737,175 (819,200) [3]; 5 of 5 at 422,632 (window of 450,560, `yarn:4`) [4]; without scaling 5 of 5 at 251,748 on three cards and on two [13]. Effect of YaRN on short requests: not tested [3] |
| [Qwen3.8-Flash-Next](qwen3.8-flash-next.md) | 262,144 [5] | 262,144 x 8 [2] | No shipped config extends it. The publisher describes static YaRN, factor 4, up to 1,000,000, and warns it can affect short texts [5]; `rope-scaling` is the Radiance setting [6] | 9 of 9 passphrases at about 49,000 tokens and 8 of 9 at about 95,000, the miss a refusal (`flashnext-4gpu-bf16i8`) [7]. 3 of 3 planted codes in one 490,883-token prompt (2110.12.2, four GPUs, bf16_i8, YaRN factor 4) [12]. This was a retrieval check, not a general quality or capacity test. 5 of 5 keys at 251,748 (`flashnext-4gpu`, `flashnext-tp2xtx`, `flashnext-tp2xtx-r9700`) [13]. |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) | 1,048,576 [8] | 1,048,576 x 4 [13] | No scaling needed [8] | 5 of 5 planted keys at 1,027,285 input tokens with `qwen4-tp2-xtx-iq4r`, and with the limit raised on the other two layouts [13]. Decode speed by cache size [9] |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) | 1,048,576 [8] | 1,048,576 x 8 [13] | No scaling needed [8] | 5 of 5 planted keys at 1,011,804 input tokens on two cards and on three; the prompt took 21 to 22 minutes [13]. One 522,238-token prompt, planted fact found (TP2, window of 1,048,576) [10]; a 260,116-token session, found [11] |
| [NemoChonk Nano 95B-A7B](nemochonk-nano-95b-a7b.md) | 1,048,576 [8] | 1,048,576 x 4 [13] | No scaling. The separate capacity trial uses 1,048,576 x 2 with drafting off. | 5 of 5 planted keys at 1,011,127 input tokens [13]. [Three codes recovered in a cold 250,000-token prompt](../../../../evidence/2026-12-22-nemochonk/README.md#cold-retrieval-with-drafting). [Two completed million-token sessions](../../../../planning/completed/run-nemochonk-tp3/NCK11.md) on the capacity split |
| [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md) | 262,144 [8] | none shipped | `rope-scaling` is the Radiance setting [6] | Not tested by us |

Upstream Radiance reports its own long-context checks [6]: Qwen3.8-27B, Qwen3.6-35B-A3B and Flash-Next at YaRN factor 2
with retrieval near 500,000 tokens; Muse Glimmer with retrieval at 495,000 tokens unscaled and 913,000 with `yarn:8`.
These are upstream's results, not runs on our hardware.

Most shipped configs state no length: one session can use the model's maximum or the whole cache, whichever is smaller.
Five state a shorter one, because a longer session would move experts off the cards: `qwen4-tp2-xtx-iq8r` (262,144),
`qwen4-r9700-iq4r` (393,216), `flashnext-tp2xtx` (131,072), `flashnext-tp2xtx-r9700` (65,536) and `flashnext-r9700`
(8,192). Their longer results in the table were taken with the limit raised.
All sessions share the cache, so they cannot all be that long at once, and a long window does not mean the model stays
accurate. Retrieval checks show that planted facts were found, not that reasoning at depth holds.

The [candidate configs](../../../../../engines/radiance/configs/candidates/) are not shipped and are not listed here.

## Sources

1. `max_position_embeddings` in the model's published `config.json` and in the served `.rad` header.
2. The shipped [configs](../../../../../engines/radiance/configs/README.md) (`max-model-len`, `max-num-seqs`, `rope-scaling`).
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
