# NemoChonk Nano 95B-A7B

Use [nemochonk-tp3-xtx](../../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml) at stock power. Two RX 7900 XTX cards each own half the dense feed-forward rows. The Radeon AI PRO R9700 owns sparse attention, the index and the KV pool. All three run experts. The split is 214/214/84 experts per layer; the RX 6900 XT stays free.

## Container and startup

Under the model root use `nemochonk-nano-95B-A7B/rad/iq8r-i8head/nemochonk-nano-iq8r-head.rad` from the [registry](../../../../../config/models.toml). It combines an IQ8R trunk, INT8 output head and packed MXFP4 experts. The earlier `nemochonk-nano-iq8r.rad` cannot draft because its MTP projection is incompatible. Renaming it will not fix that.

Use a matching 2.13.0 build. Set `CFG` to the full path of the native YAML file. Inspect it with `bc-serve explain nemochonk-tp3-xtx --native-config "$CFG" --json`. Supplying only a config directory can show schema defaults. Verify eight configured sequences, the `bf16_i8` cache and the expert split under `values.engine` and `values.tuning`. Check available memory on the two XTXs and R9700 and run `bc-serve serve nemochonk-tp3-xtx --native-config "$CFG"`. Allow the startup canary to finish. Check for three Nano rank spans, three draft tokens, block verification and the coupled verify counter on sampled requests. The XTXs require `spechub_gfx11` and the R9700 requires `spechub`. Check mover summaries after shutdown. Expert promotions warrant investigation before trusting a throughput sample.

## Performance and context

Published bundle [2130.6.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.6.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `90b9e75e`) on its second run: the first failed when NemoChonk hung on its first request, seen once in 13 starts, deferred until it recurs ([RSC65](../../../../../docs/planning/completed/run-serving-configuration/RSC65.md)). The [2130.1.0 measurements](../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| nemochonk-tp3-xtx | 198.0 | 3889 | 182.6 | 574.1 | 71.8 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| nemochonk-tp3-xtx | 311.6 | 1087.7 | 3.12 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

The current layout against the earlier one, in tokens/s over all clients at temperature zero, two starts each
([NCK25](../../../../evidence/2026-12-27-nck25/README.md)):

| Layout | Shared cache | Prompt t/s | 1 client | 4 clients | 8 clients |
| --- | ---: | ---: | ---: | ---: | ---: |
| 214/214/84, 16/8 (2130.6.0) | 2,665,024 | 3794, 3816 | 183, 183 | 389, 387 | 583, 567 |
| 164/164/184, BF16 (2130.5.0) | 1,048,640 | 4068, 4165 | 198, 197 | 422, 438 | 637, 640 |

Since NCK27 the same layout holds [2,674,912 tokens](../../../../evidence/2026-12-27-nck27/README.md), with every expert on
a card and no expert moved. With every expert on a card the start takes no host pool: its host pool buffers are 4.95 GB
in place of 62.6 GB, and the automatic RAM cache is 32,464 MiB, 1.5x the card cache.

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
