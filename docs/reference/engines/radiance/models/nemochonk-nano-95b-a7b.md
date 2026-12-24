# NemoChonk Nano 95B-A7B

Use [nemochonk-tp3-xtx](../../../../../engines/radiance/configs/nemochonk-tp3-xtx.yaml) at stock power. Two RX 7900 XTX cards each own half the dense feed-forward rows. The Radeon AI PRO R9700 owns sparse attention, the index and the KV pool. All three run experts. The split is 164/164/184 per layer and the 6900 XT stays free.

## Container and startup

Under the model root use `nemochonk-nano-95B-A7B/rad/iq8r-i8head/nemochonk-nano-iq8r-head.rad` from the [registry](../../../../../config/models.toml). It combines an IQ8R trunk, INT8 output head and packed MXFP4 experts. The earlier `nemochonk-nano-iq8r.rad` cannot draft because its MTP projection is incompatible. Renaming it will not fix that.

Use a matching 2.12 build. Set `CFG` to the full path of the native YAML file. Inspect it with `bc-serve explain nemochonk-tp3-xtx --native-config "$CFG" --json`. Supplying only a config directory can show schema defaults. Verify four sequences, BF16 and the expert split under `values.engine` and `values.tuning`. Check available memory on the two XTXs and R9700 and run `bc-serve serve nemochonk-tp3-xtx --native-config "$CFG"`. Allow the startup canary to finish. Check for three Nano rank spans, three draft tokens, block verification and the coupled verify counter on sampled requests. The XTXs require `spechub_gfx11` and the R9700 requires `spechub`. Check mover summaries after shutdown. Expert promotions warrant investigation before trusting a throughput sample.

## Performance and context

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). [Gate E](../../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| nemochonk-tp3-xtx | 197.9 | 3586 | 196.2 | 424.7 | 53.1 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. See the evidence for easy-prompt throughput, engine step counters, mixed-load TTFT and repeatability. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

The [development measurements](../../../../evidence/2026-12-22-nemochonk/README.md) and [adaptive window study](../../../../evidence/2026-12-22-nemochonk/adaptive.md) cover earlier drafting, concurrency and retrieval trials. Greedy continuations may differ near a tie; compare log probabilities and final answers. The shipped preset allows eight sessions and uses adaptive MTP up to depth 3, BF16 cache and `prefill-interleave: "auto:1"`. One request can use up to 1,048,576 tokens, prompt and reply together; all sessions share the cache, which takes what the cards hold (about 1,243,000 tokens).

The [context table](README.md) distinguishes the aggregate BF16 pool from the per-request limit. For two simultaneous million-token requests the [capacity experiment](../../../../../engines/radiance/configs/candidates/nemochonk-tp3-pair-2x1m.yaml) uses a different expert split and disables speculation. Keep BF16 for long requests. Mixed cache saved memory but missed the quality target.

Prefix reuse is enabled in VRAM. Leave `host-kv-mib: 0` on this build. In the [reuse check](../../../../evidence/2026-12-22-nemochonk/README.md#prefix-reuse-and-ram-admission), a 34304-token prompt reused 32768 tokens even after six other chats. Automatic RAM sizing advertised 5805 MiB while the engine disabled transfers on this layout. Check the startup tier report before relying on host copies.

To roll back, stop the serving owner, verify that its processes have released the cards and restore the previous release and profile. For isolation, use the [single R9700 control](../../../../../engines/radiance/configs/candidates/nemochonk-r9700.yaml) via `--native-config` with only the R9700 visible. See the [deployment guide](../../../../guides/RADIANCE_EXTENSIONS.md#nano-95b-a7b-deployment-trial).

### Short-batch expert decode

The 2121.3.0 release includes the XTX expert input-reuse change. The [development comparison](../../../../evidence/2026-12-23-nck26-up/README.md#engine-abba) used a different cache and build; its rates are not current-release measurements.

### Repeatability at temperature zero

Adaptive drafting changes the number of verified rows as step costs change.
Floating-point rounding can then change a token choice. For repeat checks,
set `draft-window: fixed` in a local copy and keep the three-token ceiling.
[Gate E evidence](../../../../evidence/2026-12-23-nck22-helper/README.md)
reports the shipped timing run separately from the fixed repeat.
