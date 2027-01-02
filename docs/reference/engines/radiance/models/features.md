# What BigCherry releases added to Radiance, as of 22 December 2026

One table of the features our releases offer over upstream Radiance. It was written on 2026-12-22 (AEDT) from the
release patch set (`serving-core` in [recipes.toml](../../../../../engines/radiance/recipes.toml)), the shipped
[configs](../../../../../layouts/radiance/README.md) and existing records. Nothing was run for it.

The table compares the Radiance 2.11.0 releases with upstream 2.12. It has not been repeated for 2.13 or 2.14; for the current features see [BigCherry features](../BIGCHERRY_FEATURES.md). See the [RUM64 evidence](../../../../evidence/RUM64/README.md) for the changes selected for 2.12.

- **yes**: upstream has it; our copy goes with the bump.
- **candidate**: an upstream option may replace ours; not compared by a run.
- **no**: upstream has nothing for it.
- **partly**: upstream covers some cases; the rest are ours.

The patch-level verdicts behind the column are in [the last section](#patch-by-patch-against-212).

The "Proof" column links the record that supports the feature. A record shows what it measured and no more: several
are correctness or acceptance runs on one layout, not a speed gain. **not measured** means there is no record of the
feature's effect.

Configs: **27B-3** the four three-card Qwen3.8-27B files; **27B-2** `qwen27b-2xtx`; **GL** the three Glimmer files
(**GL-3** the two three-card ones); **NC** `nemochonk-tp3-xtx`; **Q4** the three Qwen4 files; **FN-H** the nine Flash-Next files with helpers; **FN-1**
`flashnext-r9700`. A dash means no shipped config turns it on. "Automatic" features have no key.

## Several cards, several GPU generations

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Tensor parallel across generations | RDNA3 and RDNA4 cards share one model | `tp`, `x-bigcherry.ranks` | 27B-3, GL-3, NC | no (one GPU family per engine) | [release tests](../../../../evidence/2026-11-24-gate-e-runs/README.md) |
| Uneven split by card | a bigger card holds more heads and rows | `tp-ownership` | 27B-3, GL-3, NC | no | 27B: [VTP14](../../../../planning/completed/run-dense-27b-virtual-tp/VTP14.md); Glimmer: [GLM04](../../../../planning/completed/run-glimmer-tp3/GLM04.md) |
| Own memory split per card | an uneven dense world pages more cache | automatic | 27B-3, GL-3 | partly (`expert_tiered` only) | not measured |
| All-reduce over host memory, three cards | less waiting on the slow PCIe link | `x-bigcherry.tuning.tune-pin` | 27B-3, GL, NC | no (three ranks get even shards, no pieces) | [VTP36](../../../../evidence/2026-11-13-vtp36-allreduce/), [pieces A/B](../../../../evidence/2026-11-24-vtp36-pieces-min-ab/) |
| Same draft on every rank | stops a mixed-card GPU fault while drafting | automatic | 27B-3 | no | [VTP31](../../../../planning/completed/run-dense-27b-virtual-tp/VTP31.md) (fault found; no A/B of the fix) |
| Overlapped (pipelined) prefill | faster first token on long prompts | `pipelined-prefill` | 27B-3, 27B-2 | partly (two ranks, one prompt, no decode rows) | [VTP14](../../../../planning/completed/run-dense-27b-virtual-tp/VTP14.md), [VTP42](../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md) |
| Prefill admission order | a waiting long prompt cannot crowd out the rest | `prefill-governor` | 27B-3 (the two `long` files) | candidate (`busy-prefill-chunk`, `prefill-interleave`, `sched-max-wait-ms`) | [VTP42](../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md) |
| Glimmer overlapped prefill | the same for Glimmer | automatic | GL | no | [GLM10](../../../../evidence/2026-12-22-glm10-pipelined-prefill/README.md) |

## Flash-Next helpers (experts on other cards)

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Remote expert helpers | other cards compute experts the engine card cannot hold | `x-bigcherry.helpers` | FN-H | no (upstream's CPU tail is another thing, not compared) | [patch record](../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [helper layouts](../../../../evidence/2026-12-15-qwen4-helper-layouts/) |
| Combine on the helper | helpers return one summed result | `x-bigcherry.helper.combine` | five of FN-H | no | thread count: [ENG05](../../../../evidence/2026-11-20-eng05-combine-threads/); gain over not combining: not measured |
| Heat seed | the busiest experts are placed first | `x-bigcherry.handoff.heat` | FN-H | candidate (`expert-profile`, `expert-pin-top`) | [RUM36](../../../../evidence/2026-12-07-rum36-engine-first-ownership/) |
| Experts on the engine card too | spare engine memory holds the hottest experts | automatic | FN-H | no (no helpers) | [RUM36](../../../../evidence/2026-12-07-rum36-engine-first-ownership/) |
| Live expert moves | placement follows the traffic | on only when a calibration record exists ([how](../LIVE_PLACEMENT.md)) | none by config | candidate (static only) | [quality gate not passed](../../../../evidence/2026-11-22-rhp22-quality-disposition/README.md); speed gain not measured |

## Memory and long conversations

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| `bf16_i8` KV cache on the cards we use | better quality than `fp8`, fewer tokens per GiB | `kv-cache-dtype: bf16_i8` | 27B-3 (three of four), 27B-2, GL (two of three), NC, FN-H (two) | no | [27B standard](../../../../evidence/2026-11-29-kv-bf16i8-standard/), [Flash-Next retrieval](../../../../evidence/2026-11-19-eng06-bf16i8/README.md) |
| Host RAM cache sized for you | no MiB number to work out | `x-bigcherry.memory.host-kv-mib: auto` | 27B-3, 27B-2, GL, NC, Q4 (the two XTX pairs) | no | [full-size run](../../../../evidence/2026-12-02-rsc30-ram-cache-fullsize/) (the cache; not the sizing rule) |
| Experts first | with no cache size stated, every expert stays on its card and the cache takes the rest | `kv-cache-priority` (`experts-first` is the default) | NC; every other expert layout states its cache size | no | [NCK27](../../../../evidence/2026-12-27-nck27/README.md) |
| Host weight pool | Sizes the pinned expert pool per rank and caps it to available host memory | Automatic during measurement | Native measured layouts | no | [RSC45](../../../../planning/completed/run-serving-configuration/RSC45.md) |
| Overlap cache method | host copies of entries still in VRAM stay reusable | `kv-cache-method: overlap` | all | no | [overlap](../../../../evidence/2026-12-01-rsc30-overlap/) |
| Early prefix publication | a second request reuses a prefix still being read | `prefix-cache-early-publish` | 27B-3, 27B-2 | no | not measured |
| Host cache integrity check | a corrupted restore is recomputed, never served | `x-bigcherry.memory.kv-tier-verify` | — | no | [GPU run](../../../../evidence/2026-11-30-rsc26-tier-verify-gpu/) |
| Host cache fixes and counters | correct restores; shows tokens reused from RAM | automatic | all with a RAM cache | no | [restore run](../../../../evidence/2026-11-30-rsc21-tier-restore/); the counters and lost-restore fix: not measured |
| Sessions larger than the pool; growth errors | long sessions start; a clear error when they cannot | automatic | all | no | [large sessions](../../../../evidence/2026-11-29-rsc17-large-sessions/), [growth error](../../../../evidence/2026-11-29-rsc18-growth-error/) |

The host pool holds weights. The host KV tier holds conversation cache entries.
When the preferred weight pool would exceed available host memory, the launcher
checks whether a smaller pool plus the experts on the card can hold the model.
A limited start reports the preferred and selected MiB per rank. Its manifest
records the final ceiling in `spec.plan.resource_inputs.host_pool_limit_mib` for replay.
Later measurements during startup can lower the ceiling by the measured shortfall
but cannot raise it. The field is absent when the
preferred pool fits. A refusal reports the required pool and available memory.

With no helpers, and every rank's own final split holding all of its experts, the host pool is 0: nothing is pinned for
expert overflow. The proof is made again at every start from a stored measurement. If a zero pool does not hold, the start
keeps the ordinary pool and says so; it does not fail for it. A host drafter or `copyless_residents` keeps experts in host
memory, so the pool is never 0 there.

## Kernels and model support

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Our kernel libraries (`libr2d`, `libr3d`, `libr4d` with `-bc`) | tuned rows for low-precision weights on RDNA2, 3 and 4 | `server.kernels` | all | partly (upstream has its own rows) | per row in the [kernel catalogue](../KERNEL_CATALOG.md) |
| Qwen4 device tables | Qwen4 tables stay on the card | automatic | Q4 | no | [device tables](../../../../evidence/2026-12-08-qwen4-device-tables/README.md) |
| GDN update without spills | less memory traffic on Qwen4 | automatic | Q4 | no | [plugin A/B](../../../../evidence/2026-12-10-kab08-bc-plugin-ab/) |
| int8 and MoE speed changes carried from 2.9.0 | recover decode speed lost in 2.11.0 | automatic | varies | no | not measured on the shipped build |
| Launch chaining fixes | decode speed on chained launches | automatic | varies | yes for the upstream change; the extension on top is dropped, not compared | not measured |
| Muse Glimmer reply parser | two tool calls in one reply no longer leak framing | automatic | GL | yes | [patch record](../../../../../engines/radiance/patches/archive/rad0122_muse_channel_parser/SUMMARY.md) (card check) |

## Setup and operation (`bc-serve`)

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Measured memory plan, stored and reused | later starts skip measuring | automatic on a `bc-serve` start | all | no (plans every start) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/); time saved not measured |
| Early refusal | a wrong card set, engine or host size is refused before loading | automatic | all | candidate in part (`--check` reads the file only) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/) |
| `explain` | card-free preview of a config | `bc-serve explain` | all | candidate in part (`--check`) | not measured |
| Start, status, stop; helper clean-up | one command each; helpers die with the server | `bc-serve` | all | no (SIGTERM, `/health`) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/) |
| Power profiles with restore | undervolt while serving, stock afterwards | `x-bigcherry.power.profile` | GL and NC state `stock`; others take the site default | no | [qualification](../../../../evidence/2026-11-29-power-qualification/), [27B power and speed](../../../../evidence/2026-11-30-27b-power-matrix/README.md) |
| Quality runs with helpers | KL score of a helper layout | `bc-serve quality` | — | candidate without helpers (`--kld-*`) | not measured |
| Release installer and `init` | install a release and get a starting config | `bc-release`, `bc-serve init` | — | no (Docker notes only) | [release tests](../../../../evidence/2026-11-24-gate-e-runs/README.md) |

## Not in releases

Route recording and replay, the step phase trace, stream keepalive and the other diagnostic or experiment patches are
not part of a release build; see the [patch and component catalogue](../ENHANCEMENTS.md). Upstream 2.12 options that
might replace some of them are listed in ENG18 (`docs/planning/completed/tuning-radiance-engine/ENG18.md`).

Upstream's fleet serving (several models behind one engine process) is not used. `bc-serve front` serves several
layouts on one port, one loaded at a time, and keeps each model's RAM cache over a swap; see the
[serving README](../../../../../engines/radiance/components/serving/README.md#one-listener-for-several-managed-configurations).

## Patch by patch against 2.12

Every patch of the production set on the 2.12 port branch (548fcad34), read against upstream 2.12.0 (45bdf760) on
2026-12-22 (AEDT). Source reading only; nothing was built or run. `rad0036` is not repeated here (reviewed separately,
as were `rad0055` and `rad0095`, which are not in the production set).

**Result: keep all 46.** None can be retired or shrunk because upstream 2.12 now covers it; the port had already dropped
what upstream took. "Lines" is the length of the patch's `patch.py`.

| Patch | Lines | Why upstream does not cover it |
| --- | ---: | --- |
| `rad0002_moe_remote_handoff` | 1573 | no remote GPU helpers upstream (its CPU tail is another thing) |
| `rad0011_plan_memory` | 482 | no `--plan-memory`; `--check` does not open a model |
| `rad0016_vtp14_rank_code_selection` | 551 | one GPU family per engine (`core/engine_bringup.cpp`, card choice); gfx11 with gfx12 is refused |
| `rad0017_vtp14_n3_shared_rendezvous` | 242 | no rendezvous shared between kernel libraries |
| `rad0018_vtp14_n2_tp_ownership` | 410 | `--shard-attn` and `--tp-attn-split` split evenly; no per-rank counts |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 323 | as rad0018, for the Qwen int8 plugin |
| `rad0020_vtp14_tp3_pipelined_prefill` | 187 | `arch/qwen35_fp8` pipelines at two ranks only, with no options |
| `rad0021_vtp14_weighted_twoshot_3rank` | 149 | `ar_twoshot_3rank_exact` (libr4d) shards evenly; now a rule of `libexchange` (KSR13) |
| `rad0024_ts3_decode` | 98 | no weighted three-rank path at decode sizes; now a rule of `libexchange` (KSR13) |
| `rad0025_multiseq_pipelined_prefill` | 342 | upstream runs more than one sequence serially (`pipe_ready`) |
| `rad0026_mixed_pipelined_prefill` | 232 | upstream runs a step with decode rows serially (`pipe_ready`) |
| `rad0027_mixed_one_pipelined_prefill` | 305 | as rad0026 |
| `rad0028_rank_consistent_block_drafts` | 221 | candidates are merged over ranks, each rank still selects its own token |
| `rad0029_rank_own_split` | 127 | upstream re-splits uneven worlds under `expert_tiered` only; this is the dense case |
| `rad0030_int8_pipelined_prefill` | 43 | the fused fold still assumes one scale group |
| `rad0032_ts3_duplex` | 350 | no duplex pieces in the three-rank two-shot; now a rule of `libexchange` (KSR13) |
| `rad0033_ts3_once` | 259 | the second hop still writes one copy per peer; now a rule of `libexchange` (KSR13) |
| `rad0048_abi44_kv_contract` | 299 | no `bf16_i8` KV type |
| `rad0049_qwen4exp_e4m3_kv` | 322 | no `fp8` KV for Qwen4exp; no shipped config uses it (see below) |
| `rad0050_b16_kv_runtime_contract` | 460 | no `bf16_i8` KV type |
| `rad0051_b16_kv_kernels` | 604 | no `bf16_i8` kernels |
| `rad0052_b16_kv_geometries` | 473 | no `bf16_i8` kernels |
| `rad0064_owned_weighted_head` | 13 | needed by the uneven split (rad0018) |
| `rad0070_managed_native_entry` | 208 | `bc-serve` hand-over; not an upstream concern |
| `rad0073_growth_error_status` | 28 | the scheduler still treats any KV error as a full pool |
| `rad0074_session_beyond_pool` | 45 | no per-rank KV capacity report |
| `rad0076_tier_kernels_per_rank` | 100 | tier copy kernels are resolved without a rank; needed with rad0016 |
| `rad0078_sessions_fresh` | 68 | `/sessions` still reused for 5 s with no age |
| `rad0079_tier_rebind_lost` | 89 | a failed rebind still reports the restore as whole (`core/engine.cpp`) |
| `rad0080_tier_host_tokens` | 422 | no count of tokens reused from host RAM |
| `rad0081_tier_verify` | 189 | only a debug variable that logs a mismatch and serves the bytes anyway (`core/runtime/tierexec.cpp`) |
| `rad0082_kv_cache_method` | 427 | one tier method only |
| `rad0083_prefix_early_publish` | 235 | a prefix is published at close or preemption only (`publish_prefix`) |
| `rad0098_explicit_rank_arch` | 64 | the fleet still requires one GPU family per engine (`core/fleet/fleet.cpp`) |
| `rad0101_qwen4_whole_expert_split` | 84 | `--expert-split` exists, the Qwen4 plugin does not use it |
| `rad0102_native_device_weight_tables` | 80 | no table hand-over; used by the helper prequeue |
| `rad0106_moe_route_observer` | 128 | route callback now maintained in `moe-remote/engine` (RUM75) |
| `rad0107_gdn_update_no_spill` | 31 | upstream kernel unchanged at the patched lines |
| `rad0111_moe_route_report_opt_out` | 41 | the route report cannot be turned off; used by `moe-remote` |
| `rad0112_int8_kpar_launch` | 53 | upstream launch settings unchanged |
| `rad0115_moe_down_tiles` | 22 | upstream thresholds unchanged |
| `rad0116_kpar2_unchained_only` | 24 | upstream selection unchanged |
| `rad0119_qsa_score_row_libr3d` | 24 | the generic row still matches first |
| `rad0120_glm03_kvfirst` | 173 | no uneven split, so no first KV head |
| `rad0121_glm04_museglimmer_owned` | 85 | no uneven split in the Glimmer plugin |
| `rad0128_glm10_pipelined_prefill` | 197 | no pipelined prefill in the Glimmer plugin |
| `rad0155_expert_split` | 172 | `--expert-split` exists, the Hy4 plugin does not use it and a model that ignores the list starts anyway |

Total: 11054 lines.

One removal is possible by choice rather than because upstream covers it: `rad0049_qwen4exp_e4m3_kv` (295 lines) serves
`kv-cache-dtype: fp8` on Flash-Next, which no shipped config selects. The cheapest check is a build of the composed
source without it (the `bf16_i8` patches touch the same plugin), then one Flash-Next start on `flashnext-4gpu-bf16i8`.
