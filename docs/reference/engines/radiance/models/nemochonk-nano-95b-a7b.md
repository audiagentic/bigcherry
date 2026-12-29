# NemoChonk Nano 95B-A7B

Use [nemochonk-tp3-xtx](../../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml). It uses the host's default power profile, on trial
since 29 December 2026 (`power: {profile: stock}` goes back); earlier layout experiments used stock power. Two RX 7900 XTX cards each own half the dense feed-forward rows. The Radeon AI PRO R9700 owns sparse attention, the index and the KV pool. All three run experts. The split is 214/214/84 experts per layer; the RX 6900 XT stays free.

## Features enabled

The production layout [nemochonk-tp3-xtx](../../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml), as of 29 December 2026. What each feature does across models, and its proof, is in [features](features.md); key defaults are in [settings](../SETTINGS.md). This says what is switched on, not that each was measured on this model.

| Feature | What it does here |
| --- | --- |
| Three cards, mixed generations (`tp: 3`, exact) | two RX 7900 XTX and one R9700 share the model |
| Uneven split (`tp-ownership`) | the R9700 takes the sparse attention (all 16 query heads and the KV pool) and no dense feed-forward rows; the XTX take 6,144 rows each. Delta-net heads `lk`/`lv` are 10/10/4, shared-expert rows 1,536/1,536/1,024 |
| Experts on all three cards | 214/214/84 routed experts (`expert-split`, `expert_tiered`) |
| Adaptive MTP drafting, up to 3 tokens | coupled drafting with block verify |
| `prefill-interleave: auto:1` | automatic number of decode steps between prompt chunks |
| `bf16_i8` KV cache | BF16 keys and INT8 values |
| Vision tower in host RAM | leaves VRAM to the KV cache |
| RAM cache, `overlap`, size `auto` | conversations that leave VRAM return without being read again |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; in current source since 29 December) |
| Host weight pool, 8,192 MiB requested | pinned host memory for experts that overflow a card; a start that holds every expert on its card uses none |
| Reasoning effort map | `medium` runs as `high`, `xhigh` as `max` |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: overlapped prefill (`pipelined-prefill: off`), peer access (`p2p: off`), the `copy-all` cache method, the prefill governor and the RAM cache integrity check. No helper card is used.

## Container and startup

Under the model root use `nemochonk-nano-95B-A7B/rad/iq8r-i8head/nemochonk-nano-iq8r-head.rad` from the [registry](../../../../../config/models.toml). It combines an IQ8R trunk, INT8 output head and packed MXFP4 experts. The earlier `nemochonk-nano-iq8r.rad` cannot draft because its MTP projection is incompatible. Renaming it will not fix that.

Use a matching 2.13.0 build. Set `CFG` to the full path of the native YAML file. Inspect it with `bc-serve explain nemochonk-tp3-xtx --native-config "$CFG" --json`. Supplying only a config directory can show schema defaults. Verify eight configured sequences, the `bf16_i8` cache and the expert split under `values.engine` and `values.tuning`. Check available memory on the two XTXs and R9700 and run `bc-serve serve nemochonk-tp3-xtx --native-config "$CFG"`. Allow the startup canary to finish. Check for three Nano rank spans, three draft tokens, block verification and the coupled verify counter on sampled requests. The XTXs require `spechub_gfx11` and the R9700 requires `spechub`. Check mover summaries after shutdown. Expert promotions warrant investigation before trusting a throughput sample.

## Performance and context

Published bundle [2130.10.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.10.0), 29 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [release measurements](../../../../evidence/2026-12-29-radiance-2130.10.0/README.md) record Gate E passing on five production presets at layout revision `8ef171a4f`. Layouts are separate from the runtime; later layout changes are not covered.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| nemochonk-tp3-xtx | 188.6 | 3746 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nemochonk-tp3-xtx | 182.0 | 582.0 | 308.9 | 1112.7 | 3.10 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. The 27B quick figures are from a separate quiet repeat of the same release; its original quick sample was affected by host load. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

Earlier [layout comparisons](../../../../evidence/2026-12-27-nck25/README.md) and [expert-first memory sizing](../../../../evidence/2026-12-27-nck27/README.md) are retained as development evidence. Bundle 2130.8.0 can omit the host expert pool when all ranks prove their experts fit on the cards; it falls back to the ordinary pool if that proof fails. The reported shared cache capacity is an allocation limit, not a long-context quality result.

The [development measurements](../../../../evidence/2026-12-22-nemochonk/README.md) and [adaptive window study](../../../../evidence/2026-12-22-nemochonk/adaptive.md) cover earlier drafting, concurrency and retrieval trials. Greedy continuations may differ near a tie; compare log probabilities and final answers. The layout allows eight sessions and uses adaptive MTP up to depth 3, BF16 keys, INT8 values and automatic cache sizing. One request can use up to 1,048,576 tokens, prompt and reply together.

The [context table](README.md) distinguishes aggregate capacity from the per-request limit. The post-release [NCK25 development evidence](../../../../evidence/2026-12-27-nck25/README.md) records an allocation study with all experts resident; its capacity and rates do not qualify a release. The drafter retains BF16 values. The earlier rejection compared the caches directly, so it could not distinguish normal rounding differences from a loss against native BF16 weights. The linked evidence records the capacity, speed and quality trade-offs of that development configuration. Capacity alone does not establish accuracy at the context limit.

Prefix reuse is enabled in VRAM. The layout uses `host-kv-mib: auto` with resumable checkpoint storage. In the [reuse check](../../../../evidence/2026-12-22-nemochonk/README.md#prefix-reuse-and-ram-admission), a 34304-token prompt reused 32768 tokens even after six other chats. Automatic RAM sizing advertised 5805 MiB while the engine disabled transfers on this layout. Check the startup tier report before relying on host copies.

To roll back, stop the serving owner, verify that its processes have released the cards and restore the previous release and profile. For isolation, use the [single R9700 control](../../../../../layouts/radiance/test/nemochonk-r9700.yaml) via `--native-config` with only the R9700 visible. See the [deployment guide](../../../../guides/RADIANCE_EXTENSIONS.md#nano-95b-a7b-deployment-trial).

### Short-batch expert decode

The 2121.3.0 release includes the XTX expert input-reuse change. The [development comparison](../../../../evidence/2026-12-23-nck26-up/README.md#engine-abba) used a different cache and build; its rates are not current-release measurements.

### Repeatability at temperature zero

Adaptive drafting changes the number of verified rows as step costs change.
Floating-point rounding can then change a token choice. For repeat checks,
set `draft-window: fixed` in a local copy and keep the three-token ceiling.
[Gate E evidence](../../../../evidence/2026-12-23-nck22-helper/README.md)
reports the shipped timing run separately from the fixed repeat.

## Radiance 2.14.0 candidate

The [stock-power comparison](../../../../evidence/2026-12-29-rum79-radiance-2140/window.md) measured 12.14 and 25.12 ms per decode step on easy prompts at one and eight clients. Real prompts took 11.74 and 23.90 ms per step. The cold long prompt reached its first response in 1.613 s. Gate E will replace these candidate figures after release.
