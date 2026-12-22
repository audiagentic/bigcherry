# NemoChonk Nano 95B-A7B

Use [nemochonk-tp3-xtx](../../../../../engines/radiance/configs/nemochonk-tp3-xtx.yaml) at stock power. Two RX 7900 XTX cards each own half the dense feed-forward rows. The Radeon AI PRO R9700 owns sparse attention, the index and the KV pool. All three run experts. The split is 164/164/184 per layer and the 6900 XT stays free.

## Container and startup

Under the model root use `nemochonk-nano-95B-A7B/rad/iq8r-i8head/nemochonk-nano-iq8r-head.rad` from the [registry](../../../../../config/models.toml). It combines an IQ8R trunk, INT8 output head and packed MXFP4 experts. The earlier `nemochonk-nano-iq8r.rad` cannot draft because its MTP projection is incompatible. Renaming it will not fix that.

Use a matching 2.12 build. Set `CFG` to the full path of the native YAML file. Inspect it with `bc-serve explain nemochonk-tp3-xtx --native-config "$CFG" --json`. Supplying only a config directory can show schema defaults. Verify four sequences, BF16 and the expert split under `values.engine` and `values.tuning`. Under a lease for the two XTXs and R9700, check available memory and run `bc-serve serve nemochonk-tp3-xtx --native-config "$CFG"`. Allow the startup canary to finish. Check for three Nano rank spans, three draft tokens, block verification and the coupled verify counter on sampled requests. The XTXs require `spechub_gfx11` and the R9700 requires `spechub`. Check mover summaries after shutdown. Expert promotions warrant investigation before trusting a throughput sample.

## Performance and context

The [development measurements](../../../../evidence/2026-12-22-nemochonk/README.md) reached 183.63 tok/s solo and 355.94 tok/s aggregate with four clients at temperature zero. The matched undrafted arm reached 122.33 and 320.58 tok/s. These rates include short prompts. At a near tie drafting changed the greedy continuation. Compare log probabilities as well as output text when diagnosing differences.

Use the [adaptive window](../../../../evidence/2026-12-22-nemochonk/adaptive.md) and keep hybrid lookup on. The scheduler can verify one to three drafts according to acceptance and step time. The four-slot trial reached 186 tokens/s solo and 376 aggregate with four clients at temperature zero. Setting `prefill-interleave: "auto:1"` lets active replies make more progress while a new prompt loads. It increased the first-token wait for a joining 34K prompt by about three seconds.

For eight concurrent sessions set `max-num-seqs: 8` and `max-model-len: 131072` together in a copy of the profile. This holds the aggregate budget near one million tokens. The eight-slot trial reached 471 aggregate tokens/s at temperature zero and 468 at temperature one. To reproduce the fixed-window control, set `draft-window: fixed`. Adaptive verify widths can change rounding even at temperature zero. For the [undrafted control](../../../../../tools/lab/radiance/README.md#nano-drafting-and-quality) remove the adaptive window too.

The [quality report](../../../../evidence/2026-12-22-nemochonk/README.md#what-the-132-disagreements-mean) found 96.86% next-token agreement with the native trunk. Completed answers can diverge. On the [34K diagnostic](../../../../evidence/2026-12-22-nemochonk/README.md#cold-34k-failure-and-controls), a split distractor record prompted extended reasoning. Check final answers and finish reasons when setting a generation budget. In the [2.12 cold retrieval trial](../../../../evidence/2026-12-22-nemochonk/README.md#release-retrieval-after-the-aql-change) the original 250000-token prompt hit a 512-token limit and returned the correct answer after 711 tokens with a 4096-token allowance. Reserve generation within the 262144-token slot.

The [context table](README.md) distinguishes the aggregate BF16 pool from the per-request limit. For two simultaneous million-token requests the [capacity experiment](../../../../../engines/radiance/configs/candidates/nemochonk-tp3-pair-2x1m.yaml) uses a different expert split and disables speculation. Keep BF16 for long requests. Mixed cache saved memory but missed the quality target.

Prefix reuse is enabled in VRAM. Leave `host-kv-mib: 0` on this build. In the [reuse check](../../../../evidence/2026-12-22-nemochonk/README.md#prefix-reuse-and-ram-admission), a 34304-token prompt reused 32768 tokens even after six other chats. Automatic RAM sizing advertised 5805 MiB while the engine disabled transfers on this layout. Check the startup tier report before relying on host copies.

To roll back, stop the serving owner, verify that its processes have released the cards and restore the previous release and profile under the lease. For isolation, use the [single R9700 control](../../../../../engines/radiance/configs/candidates/nemochonk-r9700.yaml) via `--native-config` with only the R9700 visible. See the [deployment guide](../../../../guides/RADIANCE_EXTENSIONS.md#nano-95b-a7b-deployment-trial).
