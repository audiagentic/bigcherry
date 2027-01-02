"""Shared opportunities for offline Radiance config review. Never selects runtime defaults."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Feature:
    feature_id: str
    plan: str
    provider: str
    controls: str
    trial: str
    requires: str = ""
    maturity: str = "implemented"
    group: str = field(kw_only=True, default="")


# Controls are pointers into authored YAML, not a second option schema.
# Model keys are relative to the single model. BC keys start with x.
CATALOG = (
    Feature("kernel_selection", "NCK03",
            "native libexchange libr3d-bc libr4d-bc libr2d-bc libr2d libr3d libgeneric-gfx11 rad0102 rad0107 rad0109 rad0112 rad0115 rad0119 rad0134", "server.kernels placement ngram-placement x.kernels.attn-native x.kernels.fuse-stage x.kernels.moe-ahalf x.kernels.moe-fp16 x.kernels.moe-native",
            "Replay each rank's actual shapes and compare selected rows with the reference.", group="Kernels"),
    Feature("tensor_parallel", "NCK06",
            "native rad0016 rad0098 rad0099", "tp x.ranks",
            "Check rank-local providers and reduction order.", "multi_rank", group="Splitting across cards"),
    Feature("ownership", "NCK08",
            "rad0018 rad0125 rad0126 rad0019 rad0029 rad0063 rad0064 rad0120 rad0121", "tp-ownership",
            "Hold expert owners fixed and compare dense shares. Check scale-group boundaries.", "multi_rank", group="Splitting across cards"),
    Feature("collectives", "NCK13",
            "native libexchange rad0017 rad0150", "tp-wire tp-wire-min-kb p2p x.tuning.tune-pin",
            "Compare rank agreement, latency and first divergent layer.", "multi_rank", group="Without P2P"),
    Feature("pipelined_prefill", "NCK14", "rad0020 rad0025 rad0026 rad0027 rad0030 rad0128",
            "pipelined-prefill pipelined-prefill-min-rows",
            "Compare serial with two independent tiles. Verify overlap, scratch and cancellation.", group="Splitting across cards"),
    Feature("mixed_prefill", "NCK14", "rad0036", "prefill-governor prefill-interleave mixed-step-target-ms busy-prefill-chunk prefill-room-gate long-prefill-token-threshold preempt-wait-ms",
            "Measure cold TTFT and decode gaps under mixed requests.", group="Serving and operations"),
    Feature("grouped_prefill", "NCK15", "native span adapter", "prefill-span-pass prefill-span prefill-span-min prefill-span-first",
            "Require span above one. Count routed passes and test pipeline compatibility.", "moe", group="Experts and helpers"),
    Feature("expert_split", "NCK16", "native rad0101 rad0126 rad0155", "expert-split",
            "Verify each expert contributes once. Compare weighted ownership with equal shares.", "moe multi_rank", group="Splitting across cards"),
    Feature("expert_down_pair", "NCK26", "libr3d-bc rad0126", "",
            "Check the issued kernel and compare all output bytes with the scalar launch.", "moe", group="Experts and helpers"),
    Feature("expert_workers", "NCK17",
            "libr3moe moe-remote rad0002 rad0091 rad0094 rad0137 rad0138", "x.helpers x.helper.run x.helper.power-save x.memory.helper-budgets-mib",
            "Compare local with remote execution at the actual latent width. Include PCIe cost.", "moe", group="Experts and helpers"),
    Feature("helper_combine", "NCK10", "moe-remote", "x.helper.combine x.helper.combine-min-rows x.helper.combine-threads",
            "Replay the same routes with combine off and on. Compare errors and time.", "moe helpers", group="Experts and helpers"),
    Feature("live_policy", "RHP12", "serving", "x.handoff.heat x.handoff.heat-form x.handoff.histogram x.handoff.histogram-period-s",
            "Check the admitted calibration reason and measured hit rate.", "moe helpers", group="Experts and helpers"),
    Feature("helper_prequeue", "RUM47", "moe-remote", "x.handoff.prequeue x.handoff.small-lanes",
            "Compare ms a step with prequeue auto and off on one build; the helper log must say it is on.", "moe helpers", group="Experts and helpers"),
    Feature("live_moves", "RUM57", "moe-remote serving", "x.handoff.live-moves x.handoff.learned-placement",
            "Compare ms a step with moves off and on over the same prompts.", "moe helpers", group="Experts and helpers"),
    Feature("power_profile", "RSC24", "serving", "x.power",
            "Read the card settings while serving and after a clean stop.", group="Serving and operations"),
    Feature("hot_replicas", "NCK16", "route replay", "",
            "Replay routing heat with replica memory charged and one contribution per route.", "moe", "proposal", group="Experts and helpers"),
    Feature("asymmetric_workers", "NCK17", "worker replay", "",
            "Compare exposed handoff cost with displaced compute before adding workers.", "moe", "experiment", group="Experts and helpers"),
    Feature("cache_format", "NCK04",
            "native rad0048 rad0056 rad0127", "kv-cache-dtype state-cache-dtype",
            "Check matching stores and readers against BF16 at fixed placement, including retrieval.", group="Cache and sessions"),
    Feature("capacity", "NCK11",
            "serving rad0011 rad0073 rad0074 rad0078 rad0130 rad0136 rad0140 rad0143 rad0144 rad0146", "max-model-len kv-cache-tokens max-num-seqs max-num-batched-tokens x.memory.host-pool-mib x.memory.host-reserve-mib x.memory.host-system-reserve rope-scaling",
            "Measure admitted sessions, peak memory and final legal token at the target context.", group="Cache and sessions"),
    Feature("kv_host_tier", "RSC30",
            "kv-cache rad0076 rad0079 rad0080 rad0081 rad0082 rad0132 rad0133 rad0151", "x.memory.host-kv-mib x.memory.kv-tier-verify kv-cache-method overlap-size kv-host-tokens",
            "Compare resident and host restore under eviction. Verify the admitted pool size.", group="Cache and sessions"),
    Feature("prefix_cache", "RSC30", "native rad0083 rad0142 rad0147",
            "no-prefix-cache prefix-resume prefix-cache-early-publish checkpoint-interval checkpoint-draft-window checkpoint-slots checkpoint-policy checkpoint-dtype",
            "Compare cold fill, warm hit, cancellation and resumed output.", group="Cache and sessions"),
    Feature("sparse_selection", "NCK19", "native", "",
            "Test ties, scratch and page edges with the declared top-k.", "sparse", group="Kernels"),
    Feature("sparse_streaming", "NCK19", "2.12 Nano adapter", "kv-resident",
            "Verify provider revision and index residency. Force ring wrap and measure traffic.", "sparse", group="Cache and sessions"),
    Feature("speculation", "NCK18", "native rad0149", "num-speculative-tokens draft-window draft-short-from draft-verify",
            "Compare fixed depth with drafting disabled and record accepted IDs and rollback.", group="Drafting"),
    Feature("mtp", "NCK18", "native rad0153", "draft-coupling",
            "Confirm actual MTP weights and coupled verifier before testing adaptive depth.", "mtp", group="Drafting"),
    Feature("dflash2", "NCK18",
            "native block drafter rad0028 rad0153 rad0154", "",
            "Check matching draft weights, target taps, block length and mixed-window attention.", "dflash2", group="Drafting"),
    Feature("adaptive_mtp", "NCK18", "native", "draft-depth draft-depth-load draft-depth-min draft-depth-max draft-depth-stop",
            "Verify coupled chain support and compare committed tokens per second.", "mtp", group="Drafting"),
    Feature("suffix", "NCK18", "native", "draft-suffix draft-suffix-min-match draft-suffix-max draft-suffix-min-score",
            "Compare hits and missed work with fixed window and token verification.", group="Drafting"),
    Feature("partial_proposals", "NCK18", "draft replay", "",
            "Replay rejected positions and charge verifier and rollback time.", "mtp", "experiment", group="Drafting"),
    Feature("vision_tower_placement", "NCK09", "native", "vision-tower-placement",
            "Measure tower memory and image correctness on each placement.", "vision", group="Serving and operations"),
    Feature("mm_max_patches", "NCK09", "native", "mm-max-patches",
            "Check image patch budget at the admitted context.", "vision", group="Serving and operations"),
    Feature("output_framing", "GLM02", "native rad0129", "reasoning-effort-map",
            "Replay parallel tool calls and check streamed and complete responses.", group="Serving and operations"),
    Feature("restart", "RSC24",
            "serving rad0070", "",
            "Compare measured startup, drain and named restart with fresh admission.", group="Serving and operations"),
    Feature("expert_heat", "NCK16", "native rad0010 rad0043 rad0105 rad0111",
            "expert-pin-top", "Compare placement against held-out routes and observe load per rank.", "moe", group="Serving and operations"),
    Feature("route_replay", "NCK16", "rad0004 rad0044", "",
            "Use a diagnostic composition to replay a captured route and verify IDs.", "moe", "diagnostic", group="Serving and operations"),
    Feature("launch_order", "RUM61", "native rad0116 rad0077 rad0152", "",
            "Inspect ordered packets and collective barriers. Repeat a mixed-rank soak.", group="Serving and operations"),
    Feature("step_trace", "NCK13", "recorder rad0055 rad0084 rad0085 rad0148", "",
            "Separate phase timings and device stalls from uninstrumented throughput.", "", "diagnostic", group="Serving and operations"),
    Feature("video_linear", "LTX03", "rad0060", "",
            "Check the video adapter's rank-local linear declarations.", "multi_rank", "diagnostic", group="Serving and operations"),
    Feature("draft_fallback", "NCK18", "native",
            "draft-depth0 draft-probe draft-probe-backoff draft-min-accept draft-hybrid draft-hybrid-match",
            "Test fallback and re-entry under both repetitive and low-acceptance prompts.", group="Drafting"),
    Feature("external_parity", "NCK20", "comparison harness", "",
            "Match tokenizer, target precision, cache, placement and drafting.", "", "experiment", group="Serving and operations"),
    Feature("provider_parity", "NCK21", "pin-triage", "",
            "Recheck effective rows and retained behavior after a provider change.", group="Kernels"),
)


# What a user reads on the feature page: feature ID -> (title, what it does for you).
TEXT = {
    "kernel_selection": ("Kernel choice by card", "Picks the GPU kernel libraries and where large tables live, for each card type."),
    "tensor_parallel": ("Several cards as one engine", "Splits a model's work across two or more cards."),
    "ownership": ("Uneven work shares", "Gives each card its own share of each part of the model, so that unlike cards can work together."),
    "collectives": ("Card-to-card exchange", "Chooses how cards pass results to each other over PCIe."),
    "pipelined_prefill": ("Pipelined prompt reading", "Reads a long prompt in overlapping pieces, so that one card computes while another exchanges."),
    "mixed_prefill": ("Replies keep flowing while a prompt is read", "Shares each step between running replies and new prompts."),
    "grouped_prefill": ("Grouped expert loading for prompts", "Loads experts for several prompt positions at once in mixture-of-experts models."),
    "expert_split": ("Expert shares by card", "Sets how many experts each card computes."),
    "expert_down_pair": ("Paired expert down projection", "Two adjacent rows for the same expert share weight reads on compatible XTX cards."),
    "expert_workers": ("Helper cards for experts", "Extra cards hold and compute experts that do not fit on the engine cards."),
    "helper_combine": ("Helpers sum their own results", "While prompts are read, helper cards add up their expert outputs before sending them back."),
    "live_policy": ("Expert placement by use", "Keeps the most used experts on the faster cards, from a record of earlier use."),
    "helper_prequeue": ("Helper prequeue", "A helper card queues its next expert rows ahead of the hand-off, so each step waits less. On by default."),
    "live_moves": ("Experts that move while serving", "Moves experts between cards as the traffic changes."),
    "power_profile": ("Card power settings", "Applies a named power profile to the cards while serving and restores them on stop."),
    "hot_replicas": ("Copies of busy experts", "Keeps a second copy of much used experts."),
    "asymmetric_workers": ("Uneven helper counts", "Adds workers of different speeds."),
    "cache_format": ("Conversation cache format", "Stores the key-value cache in fewer bytes, so longer conversations fit."),
    "capacity": ("Sessions and context length", "Sets how many conversations run at once and how long each may be."),
    "kv_host_tier": ("Conversations saved in host memory", "Moves a conversation that leaves the card into RAM and brings it back without reading it again."),
    "prefix_cache": ("Reuse of repeated text", "Skips reading the part of a prompt that an earlier request already read."),
    "sparse_selection": ("Sparse attention selection", "Picks the earlier positions that a sparse-attention model attends to."),
    "sparse_streaming": ("Sparse attention index in host memory", "Streams the index of a sparse-attention model instead of keeping it on the card."),
    "speculation": ("Drafting", "Guesses several tokens ahead and checks them in one step, which makes replies faster."),
    "mtp": ("Drafting with the model's own draft head", "Uses the draft head that ships with the model."),
    "dflash2": ("Drafting with a DFlash2 drafter", "Uses a small separate block drafter."),
    "adaptive_mtp": ("Draft depth that adjusts itself", "Drafts further when the guesses are good and less when they are not."),
    "suffix": ("Drafting from the text already written", "Proposes a continuation that appeared earlier in the conversation."),
    "partial_proposals": ("Partial draft replay", "Replays rejected draft positions."),
    "vision_tower_placement": ("Where the image encoder lives", "Keeps the vision part on a card or in RAM."),
    "mm_max_patches": ("Image size budget", "Limits how many image patches one request may use."),
    "output_framing": ("Tool calls and thinking output", "Formats tool calls and reasoning the way clients expect."),
    "restart": ("Restart and drain", "Stops and starts the server cleanly, also with helper processes."),
    "expert_heat": ("Expert usage records", "Records which experts are used, for later placement."),
    "route_replay": ("Expert route replay", "Replays a recorded expert route to compare two settings."),
    "launch_order": ("Launch order checks", "Keeps the order of GPU launches consistent across cards."),
    "step_trace": ("Step timing trace", "Times the phases of each step."),
    "video_linear": ("Video model layers", "Checks the video model's linear layers."),
    "draft_fallback": ("Drafting turns itself off when it does not help", "Stops drafting on text where guesses fail and tries again later."),
    "external_parity": ("Comparison with other servers", "A harness that compares with another inference server."),
    "provider_parity": ("Kernel comparison after updates", "Checks the chosen kernels again after an engine update."),
}

# What a user must know before relying on a feature: feature ID -> its limits.
LIMITS = {
    "power_profile": "A profile is read from `<work-root>/power-profiles.yaml`. On a 7900 XTX a voltage offset needs a clock "
                     "maximum. The RX 6900 XT lists no voltage offset range and takes clock and cap settings only; its "
                     "offset is left alone and must read zero (since 2130.10.0).",
    "helper_prequeue": "Works for helpers whose experts are in IQ8R, IQR (IQ4R containers) or W4NL64. Where the helper's "
                       "weight tables cannot be claimed the start goes on without it and the helper log says why. On the "
                       "IQ8R two-card tensor-parallel layout with an R9700 helper, one client went from 20.05 to 15.5 ms "
                       "a step but eight clients fell from 444 to 334-342 tok/s (2026-12-24): set it off there for many "
                       "clients. Not used with the placement policy or forced moves. On Flash-Next with three helpers a step took 19.8 ms with it and 38.8 ms without (2026-12-22). "
                       "`small-lanes` lists a helper's small hand-off lanes (for example `[5, 32]`; on the same "
                       "layout two lanes took 24-46 % less time a decode step at 2-8 clients, 2026-12-26). `small-lanes: auto` chooses the second "
                       "lane from the session count (since 2130.10.0).",
    "helper_combine": "Acts on steps of `combine-min-rows` rows or more (256 by default), that is while prompts are read, "
                      "not on the few rows of a reply step.",
    "live_moves": "Off by default: not yet shown to be as fast as a fixed placement, and prequeue is not used with it.",
    "prefix_cache": "`checkpoint-draft-window` left out is turned on for a block drafter with a window of its own on a model "
                    "with linear state, when speculation, the prefix cache and checkpoints are on; a stated value is kept. It "
                    "makes each checkpoint slot larger (5.12 of 36.73 MiB on the one layout tried).",
}

# Settings that describe a layout or wire the hand-off together and are no feature. Every other setting needs an entry.
NOT_FEATURES = {
    "model": "the model file", "server.host": "address", "server.port": "address",
    "x.schema": "file format", "x.description": "text", "x.recommended": "label", "x.variant-of": "label",
    "x.differs": "label",
    "x.service.objective": "launcher scheduling preference", "x.service.quality": "launcher cache policy",
    "x.service.retention": "launcher cache retention", "x.handoff.shm": "mailbox name", "x.handoff.max-rows": "mailbox size", "x.handoff.small-rows": "mailbox lane size",
    "x.handoff.moe-down-tile": "fixed helper setting", "x.handoff.skip-owned": "fixed helper setting",
    "x.handoff.placement": "derived from the helper list",
    "x.helper.count": "derived", "x.helper.index": "derived", "x.helper.engine-ranks": "derived",
}


# Operational details shared with the public feature guide.
DETAILS = {
    "ownership": "Each rank budgets memory for its own layers and heads. All ranks follow the same sampled tokens and draft choices.",
    "mixed_prefill": "The prefill governor controls admission so a queued long prompt cannot crowd out smaller requests.",
    "expert_workers": "The engine can keep hot experts in spare device memory. A measured plan caps pinned host weights per rank after accounting for the experts.",
    "capacity": "By default, automatic sizing keeps experts resident first and gives remaining device memory to the cache. A session may have a larger maximum than the shared pool. Growth failures identify the exhausted resource.",
    "kv_host_tier": "Optional integrity checks recompute a damaged restore. Restore counters distinguish host reads from device hits.",
    "kernel_selection": "Qwen4 keeps lookup tables on the device. The recurrent update avoids register spills. Chained launches coordinate producers and consumers across kernels.",
    "output_framing": "Glimmer can return multiple tool calls without exposing the channel delimiters.",
    "restart": "After installation with `bc-release`, use `bc-serve init` to prepare the configuration and `bc-serve explain` to preview it without cards. The launcher checks settings before startup, reuses measured memory plans and stops helpers with the engine.",
    "provider_parity": "When checking expert quality, include helpers in the run so the comparison exercises their weights and result transfers.",
}
