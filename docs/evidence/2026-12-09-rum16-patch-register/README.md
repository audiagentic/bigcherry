# RUM16 patch and rewrite exit register — 2026-12-09

## Snapshot and acceptance boundary

Checked `node/rum16-patch-register` (HEAD `11b87fdac`, local `main` `538023ffb`). The authoritative active recipe in this branch is `engines/radiance/recipes.toml`, `serving-core` **43 patches**, pin `63965a4e2c146b131a54d2e28e4b3ab8fabc86` (Radiance 2.6.0). Local main is behind this branch, but both current main and this branch contain the same 43 serving-core members and the same 2.6.0 pin; recheck membership again on merge. The 2026-12-06 extension review is a 2.5.0 design, not proof of 2.6.0 replacement. This planning task removes **zero** code anchors or rewrite lines.

Full-retirement classes are **P** = replace patch by a verified plugin, **D** = delete after consumer/behaviour proof, **H** = missing native/upstream seam or upstream correctness fix, **S** = retain with individually verified reason and explicitly accepted exception. A kernel-row move that leaves engine admission, layout or lifecycle edits is **H**, not P. A proposal is not a completed migration.

Serving-core classification: **P 5 / D 3 / H 35 / S 0** (43). All replacements and all prospective anchor removals below remain unverified until pin-level proofs. No permanent S exception is accepted.

### Exhaustive 43-patch serving-core register

| Patch | Purpose | Class | Owner / RUM16 step | Authored anchors | Exit and next verification |
| --- | --- | :---: | --- | ---: | --- |
| `rad0008_hc_upmix_rt_sweep` | HC upmix tile sweep | P | RUM34/8 | 1 | Move measured HC kernel/tune row to provider; same-pin selected/issued row, output, rollback proof still required |
| `rad0070_managed_native_entry` | Managed native server entry | H | RUM20/9 | 14 | Native prestart plan admission and ready/stop lifecycle seam; same-pin selected/issued row, output, rollback proof still required |
| `rad0002_moe_remote_handoff` | Remote MoE handoff | H | RUM19/9 | 47 | Routed-expert executor and exact-once placement/lifetime hook; same-pin selected/issued row, output, rollback proof still required |
| `rad0011_plan_memory` | Plan memory and refit | H | RUM20/9 | 11 | Native per-rank memory plan and before-weights refit/admission; same-pin selected/issued row, output, rollback proof still required |
| `rad0016_vtp14_rank_code_selection` | Rank-specific code selection | H | RUM40/7 | 39 | Native rank-to-device/kernel eligibility; same-pin selected/issued row, output, rollback proof still required |
| `rad0017_vtp14_n3_shared_rendezvous` | Shared collective rendezvous | H | RUM21/5 | 15 | Provider collectives plus native cross-provider group lifecycle; same-pin selected/issued row, output, rollback proof still required |
| `rad0018_vtp14_n2_tp_ownership` | Asymmetric TP ownership | H | RUM38/7 | 12 | Native per-rank tensor and head ownership declaration; same-pin selected/issued row, output, rollback proof still required |
| `rad0019_vtp14_n2_tp_ownership_fp8` | Asymmetric FP8 TP ownership | H | RUM38/7 | 15 | Same native ownership ABI for quantised architecture; same-pin selected/issued row, output, rollback proof still required |
| `rad0020_vtp14_tp3_pipelined_prefill` | TP3 pipelined prefill | H | RUM32/7 | 12 | Native architecture pipeline settings; same-pin selected/issued row, output, rollback proof still required |
| `rad0025_multiseq_pipelined_prefill` | Multi-sequence pipeline | H | RUM32/7 | 21 | Shared block slicing with host sequence boundaries; same-pin selected/issued row, output, rollback proof still required |
| `rad0026_mixed_pipelined_prefill` | Mixed step pipeline | H | RUM32/7 | 10 | Native mixed pass identity and scheduler slicing; same-pin selected/issued row, output, rollback proof still required |
| `rad0027_mixed_one_pipelined_prefill` | Mixed single-sequence pipeline | H | RUM32/7 | 14 | Shared sequence/row block execution; same-pin selected/issued row, output, rollback proof still required |
| `rad0021_vtp14_weighted_twoshot_3rank` | Weighted two-shot all-reduce | P | RUM21/5 | 7 | Own selected plugin AR row and link-weighted shard tunables; same-pin selected/issued row, output, rollback proof still required |
| `rad0022_tune_pin` | Tune pin config option | D | RUM34/8 | 4 | Delete after native tune/cache consumer equivalence; same-pin selected/issued row, output, rollback proof still required |
| `rad0024_ts3_decode` | Three-rank decode collective | P | RUM21/5 | 3 | Own plugin host-mailbox AR row, threshold and replies; same-pin selected/issued row, output, rollback proof still required |
| `rad0031_ts_timeline` | Collective timeline diagnostics | D | RUM34/8 | 6 | Delete after all consumers and evidence paths checked; same-pin selected/issued row, output, rollback proof still required |
| `rad0032_ts3_duplex` | Three-rank two-shot duplex | P | RUM21/5 | 18 | Own plugin AR row and measured duplex/chain semantics; same-pin selected/issued row, output, rollback proof still required |
| `rad0033_ts3_once` | Three-rank two-shot write-once | P | RUM21/5 | 18 | Own plugin AR row and write-once exactness; same-pin selected/issued row, output, rollback proof still required |
| `rad0028_rank_consistent_block_drafts` | Rank-consistent DFlash2 draft | H | RUM21/7 | 11 | Native shared proposal synchronization; same-pin selected/issued row, output, rollback proof still required |
| `rad0029_rank_own_split` | Rank-local memory split | H | RUM20/7 | 4 | Native rank-local capacity planning; same-pin selected/issued row, output, rollback proof still required |
| `rad0012_helper_kernel_config` | Helper kernel settings | D | RUM26/2 | 4 | Delete after W4/IQ8R/IQ2 native selection and tunables; same-pin selected/issued row, output, rollback proof still required |
| `rad0030_int8_pipelined_prefill` | INT8 pipelined prefill | H | RUM32/7 | 6 | Shared prefill block for rotated INT8 operands; same-pin selected/issued row, output, rollback proof still required |
| `rad0036_prefill_governor` | Prefill governor | H | RUM35/7 | 24 | Native scheduling/admission policy extension; same-pin selected/issued row, output, rollback proof still required |
| `rad0046_retained_moe_rows` | Retained MoE activation/obsolete weights | H | RUM26/1 | 12 | Delete old FP8 weight rows; plugin live rotated had-quant; missing launcher hook; same-pin selected/issued row, output, rollback proof still required |
| `rad0048_abi44_kv_contract` | Packed KV ABI contract | H | RUM32/4 | 25 | Native physical KV descriptor and arch declaration; same-pin selected/issued row, output, rollback proof still required |
| `rad0049_qwen4exp_e4m3_kv` | Page4 E4M3 attention | H | RUM32/4 | 13 | Plugin rows first; native architecture admission and launcher seam still needed; same-pin selected/issued row, output, rollback proof still required |
| `rad0050_b16_kv_runtime_contract` | Packed KV runtime contract | H | RUM32/4 | 20 | Native KV allocation/bind/stream layout descriptor; same-pin selected/issued row, output, rollback proof still required |
| `rad0051_b16_kv_kernels` | Packed KV kernel rows | H | RUM32/4 | 50 | Plugin store/attention rows plus generic packing and reference gates; same-pin selected/issued row, output, rollback proof still required |
| `rad0052_b16_kv_geometries` | Packed KV geometries | H | RUM32/4 | 26 | Plugin geometry rows plus architecture/drafter selection; same-pin selected/issued row, output, rollback proof still required |
| `rad0053_v4_kv_layouts` | V4 and K6V4 layouts | H | RUM32/4 | 50 | Plugin packed rows plus native KV layout and admission; same-pin selected/issued row, output, rollback proof still required |
| `rad0054_attn_prefill_fp8` | FP8 attention prefill | H | RUM32/4 | 24 | Plugin rows; explicit numerical mode and launcher hook; same-pin selected/issued row, output, rollback proof still required |
| `rad0064_owned_weighted_head` | Weighted vocabulary head | H | RUM40/7 | 1 | Native weighted rank vocabulary partition; same-pin selected/issued row, output, rollback proof still required |
| `rad0074_session_beyond_pool` | Session KV capacity | H | RUM20/9 | 1 | Native typed per-rank KV capacity reporting; same-pin selected/issued row, output, rollback proof still required |
| `rad0073_growth_error_status` | KV growth error status | H | RUM20/9 | 1 | Upstream error-propagation correctness fix; same-pin selected/issued row, output, rollback proof still required |
| `rad0076_tier_kernels_per_rank` | Rank-local tier copy kernels | H | RSC30/9 | 6 | Native per-rank tier-copy resolution; same-pin selected/issued row, output, rollback proof still required |
| `rad0078_sessions_fresh` | Fresh sessions endpoint | H | RUM20/9 | 5 | Native server freshness/read extension; same-pin selected/issued row, output, rollback proof still required |
| `rad0079_tier_rebind_lost` | Lost KV tier rebinds | H | RSC30/9 | 7 | Native rejected-restore/rebind lifecycle; same-pin selected/issued row, output, rollback proof still required |
| `rad0080_tier_host_tokens` | Restored host-tier tokens | H | RSC30/9 | 27 | Native restored-token spans in plan and server receipt; same-pin selected/issued row, output, rollback proof still required |
| `rad0081_tier_verify` | Tier copy verification | H | RSC30/9 | 27 | Native copy-completion verification before visibility; same-pin selected/issued row, output, rollback proof still required |
| `rad0082_kv_cache_method` | KV cache method | H | RUM35/9 | 77 | Native prefix-tier cache policy, allocation and eviction seam; same-pin selected/issued row, output, rollback proof still required |
| `rad0083_prefix_early_publish` | Early prefix publication | H | RUM35/9 | 35 | Native committed-prefill visibility lifecycle; same-pin selected/issued row, output, rollback proof still required |
| `rad0098_explicit_rank_arch` | Explicit rank architecture | H | RUM40/7 | 6 | Native rank-device architecture exception; same-pin selected/issued row, output, rollback proof still required |
| `rad0100_dflash2_fold_kv_rows` | DFlash2 fused KV fold guard | H | ENG11/7 | 1 | Upstream dtype/available-fused-row correctness fix; same-pin selected/issued row, output, rollback proof still required |

**Anchor measurement:** counts above are authored `Edit` records exposed by `patch.py` (read-only `runpy` audit); `rad0008` uses a non-`PATCHES` form and its 1 anchor is from the source-audited A1 table. These include potentially local edits, so they are **not net upstream-only anchors that a step will remove**. RUM16 must re-run the canonical standard/union composition footprint for actual removed anchors, touched upstream files and created/deleted lines. The previous target 669→530 and union 794→579 cannot be credited from this plan update.

### Step exposures, sequencing, and actual deletion gates

| RUM16 step | Patches in this register | Authored patch Edit records affected, not removals | Exit / proof |
| --- | ---: | ---: | --- |
| 1 | 1 | 12 | Delete obsolete weight rows; keep live rotated had-quant until owned row and upstream launch seam qualified |
| 2 | 1 | 4 | Native W4/IQ8R/IQ2 tunables and selector parity, then remove helper config |
| 4 | 7 | 208 | Move attention/KV plugin rows, then retire physical layout, architecture and numerical-mode hooks on pin |
| 5 | 5 | 61 | One collective provider, exact concurrency/chain/rendezvous and mixed rank parity |
| 7 | 14 | 176 | Upstream generic rank, pipeline, scheduler and DFlash2 seams one ABI at a time |
| 8 | 3 | 11 | Consumer-gated trace and tuning deletion or owned provider rows |
| 9 | 12 | 258 | Native typed plan/refit/admission, session and tier-cache lifecycle |

Suggested bump-risk order: (1) the isolated diagnostics/tune exits in step 8, after consumer audit; (2) **RCS29 S14** atomic libr3 deletion after S13 evidence; (3) **RUM42** -bc rewrite exit and independent libr2 cleanup; (4) selected plugin collective rows and attention/KV rows (steps 5/4/1); (5) helper selector (step 2); (6) one native scheduler/plan/rank/prefix ABI at a time (steps 9/7). This prioritises legacy source text and narrow/isolated patch anchors over high-coupling ABI changes. Actual anchors removed per step: **zero today**; the table is affected scope only.

## Full-component rewrite census — not just libr3 and libr2

| Component | Native .rw files | rewrites.txt files | Total physical lines | Exit owner |
| --- | ---: | ---: | ---: | --- |
| libr3 | 11 | 1 | 1,701 | RCS29 S14 (legacy component removal only) |
| libr2 | 2 | 1 | 68 | RUM21/RUM42 independent cleanup |
| libr3d-bc | 7 | 1 | 960 | RUM42; cannot be relabelled as deletion from libr3 |
| **All components** | **20** | **3** | **2,729** | **Zero files / zero live lines in every component** |

**RCS29 S09–S13 merged; S13 qualified** in `docs/evidence/2026-12-09-rcs29-s13-rehearsal`; **S14 removal pending**. Even deleting libr3 and libr2 would leave 8 rewrite files and 960 source-changing lines in libr3d-bc. The old `19 → 0` criterion counts earlier native .rw files, not `rewrites.txt` or new location. This is a false-pass risk.

### Every current libr3d-bc rewrite has an exit (options, not proven completions)

| File | Physical lines | Concrete proposed exit, RUM42 |
| --- | ---: | --- |
| `native/r4d_attn_paged_h256_gqa6.hip.rw` | 93 | Upstream settings-driven attention launch/instantiation seam, or BC-owned launcher including pinned upstream attention body unchanged; chain/shape parity |
| `native/r4d_gemm_i8a8.hip.rw` | 156 | BC-owned gfx11 i8a8 unit with unchanged upstream include or upstream specialization seam; preserve token guards, acc-once and occupancy |
| `native/r4d_gemm_8a8_prefill.h.rw` | 70 | BC-owned gfx11 prefill specialization or upstream WMMA seam; measured rb8/rb32/IQR parity, no copied rewritten header |
| `native/r4d_gemm_mxfp4a8_decode.hip.rw` | 99 | BC-owned MXFP4 gfx11 decode unit including upstream unchanged or upstream inner-loop seam |
| `native/r4d_gemm_mxfp4a8_gemv.hip.rw` | 162 | BC-owned MXFP4 gfx11 GEMV unit including upstream unchanged or upstream inner-loop seam |
| `native/r4d_gemm_mxfp4a8_tiled.hip.rw` | 136 | BC-owned MXFP4 gfx11 prefill unit including upstream unchanged or upstream tile seam |
| `native/r4d_moe.hip.rw` | 240 | Upstream MoE activation shared-memory allocation extent plus BC-owned gfx11 W4 inner loop; output and row parity |
| `rewrites.txt` | 4 | Upstream architecture-aware wait-store counter guard, then delete storecnt→vscnt textual rule with identical gfx11 assembly |

An owned unit must include upstream source **unchanged** (measured source identity and ABI) rather than freeze a copied/reworked upstream kernel; otherwise an upstream seam or a documented, owner-accepted failure to meet the zero-edit criterion is required.

## Other compositions and promotion register

The nine non-serving diagnostic patch sets in this recipe are `moe-remote-diag: rad0004`, `routing-evidence: rad0010`, `ar-timeline: rad0023`, `step-phase-trace: rad0055`, `rad0042-diagnostic: rad0042`, `rad0043-diagnostic: rad0043`, `rad0044-diagnostic: rad0044`, `rad0045-diagnostic: rad0045`, and `ltx3-c01-diagnostic: rad0060`. RUM21/RUM34/RSC35 own their consumer audit; remove unused instrumentation, or move to a verified provider observer/architecture plug-in. `rad0045` replay-input lifecycle still requires a core seam if retained.

Experiment-only patches (deduplicated against serving-core): `rad0077_aql_karg_shadow` (RSC30; upstream launch ABI or delete), `rad0084_step_time_histogram`, `rad0085_recorder`, `rad0086_tier_tail_attribution`, `rad0090_step_probe` (RSC30/MRC09; delete diagnostics when no consumer), `rad0091_f1_native_routed_test`, `rad0092_selected_load`, `rad0093_f2s_device_routed_test`, `rad0094_f1c_iq8r_host_test`, `rad0095_stream_keepalive` (RUM19/RUM14; native routed/loader/lifecycle seams, test-only retirement), `rad0099_allow_mixed_arch` (RUM38/RUM40; native heterogenous-rank hook), `rad0101_qwen4_whole_expert_split` (RSC35; native architecture layer ownership seam), and `rad0102_native_device_weight_tables` (RUM14; native device-table lifetime). Serving-core `rad0016` and `rad0098` additionally appear in `allow-mixed-arch`: count them once, but do not skip experiment-specific proof. The `tier-rank-kernels` experiment has no patch membership.

Uncomposed on-disk packages `rad0062_iq6r_converter_gpu_arch` and `rad0063_vhead_world_ranks` have no membership here: RUM21 must prove dead/test-only and archive or give a native plugin/architecture exit before any use. **Other-branch Qwen4 additions not yet in this recipe:** ENG12 `rad0103_qwen4_tree_admission` and `rad0104_qwen4_tree_attention` need native page4 tree attention and state/hook parity (H); ENG14 `rad0105_candidate_recall` is an opt-in diagnostic to delete after evidence (D). They must enter this register with their recipe on merge, not be silently promoted. Same applies to future patches.

## Upstream header verification status and gates

Pin `63965a4e…` is explicitly recorded in this branch recipe. The reviewed 2026-12-06 plugin extension paths were inspected on Radiance **2.5.0**. Available unattested composed-vendor ABI header snapshots (`abi/rad_plugin.h`, `abi/rad_op_schemas.h`) and a scratch plugin documentation snapshot (`docs/PLUGIN.md`) demonstrate public kernel-row and architecture-plugin concepts, but are not independently attested pristine copies of the exact **2.6.0 pin**. In particular no checked exact-pin header exports a rotated FP8 quantiser launcher, attention prefill template, typed packed KV allocation/layout, host-tier cache method, or rank-owner extension. All such proposed plugin substitutes remain **unverified**, not marked completed.

Before each promotion/release bump: authenticate pristine upstream header/digest; verify plugin row/shape, architecture/block and selection order; measure source-only anchors, touched files and created/deleted LOC for identical standard and union compositions; test patch lint and compile; prove live selected and issued rows, chain/concurrent/collective lifetime, numeric outputs, dynamic allocation/copy visibility, same-pin serving throughput and rollback. Re-run all configuration and release Gate E. Closure is **0 build-time upstream source edits and 0 rewrites anywhere**, or individually accepted, evidence-backed exceptions that are explicitly **not** described as source-edit-free.

## Historical A1 anchor opportunity by step — NOT present-pin deletion

The 2026-12-06 **2.5.0** A1 table proposed the following upstream anchor deletions, which explain the older RUM16 numerical targets. They are *candidate portions of patches*, not promises of 2.6.0 success or entire patch exits:

| Step | Older A1 candidate upstream anchors | Included package numbers | Actual 2026-12-09 deletion |
| --- | ---: | --- | ---: |
| 1 FP8/MoE | 11 | 0046 | 0 |
| 2 helper selector | 3 | 0012 | 0 |
| 4 packed KV/FP8 | 67 | 0049:8, 0051:31, 0052:11, 0053:11, 0054:6 | 0 |
| 5 collectives | 47 | 0017:6, 0021:4, 0024:3, 0032:16, 0033:18 | 0 |
| 8 serving tune/trace | 11 | 0008:1, 0022:4, 0031:6 | 0 |
| **Standard total** | **139** | **669 to 530 was the previous conditional target** | **0** |
| Optional diagnostics, union only | 76 | 0055:30, 0042:24, 0045:11, 0023:7, 0004:4 | 0 |
| **Union total** | **215** | **794 to 579 was the previous conditional target** | **0** |

Recompute all quantities on this branch exact 2.6.0 pin and the same canonical compositions before asserting reductions; steps 7/9 still need native seams even though their older A1 immediate anchor savings were zero. Rewrites have independent physical-line targets: RCS29 S14 1,701; RUM42 libr3d-bc 960; libr2 retirement 68, with same-pin source and performance checks before removal.

### Exact diagnostic set names (excluded from the 43 serving-core count)

| Package | Class | Owner/step | Exit and verification |
| --- | :---: | --- | --- |
| rad0004_moe_remote_diagnostics | D | RUM34/8 | Delete only after remote MoE instrumentation has no qualification consumer |
| rad0010_routing_evidence | D | RUM21/8 | Delete or move observers after routed-work coverage and replay evidence remain accessible |
| rad0023_ar_timeline | D | RUM34/8 | Remove once collective timeline consumers are gone or provider-local |
| rad0042_kv_b16_selftest | D | RUM32/4 | Move packed-KV self tests into owned harness before removing core edits |
| rad0043_expert_stats_protected | H | RUM21/7 | Native protected expert identity in plugin statistics |
| rad0044_expert_route_record | H | RUM21/7 | Native exact routed-token observation hook |
| rad0045_expert_route_replay | H | RUM21/7 | Plugin router replay row plus native replay input lifecycle hook |
| rad0055_step_phase_trace | D | RUM34/8 | Remove patched trace after verified replacement of live consumers |
| rad0060_ltx2_tp3_linear_declare | H | RSC35/7 | Native LTX diagnostic architecture admission or archive if unused |

All nine are off the serving-core path today. Their listed exits remain unverified and must be checked before promotion; arch-specific and diagnostic hooks are not presumed plugin-replaceable.

## 2.9.0 refresh (2026-12-13)

The authoritative `serving-core` list is now **44** packages on the 2.9.0 pin. Against the 43-row register above, four left and five arrived; every other row keeps its class and exit.

Left the composed set (archived unchanged under `engines/radiance/patches/archive/`): `rad0008_hc_upmix_rt_sweep` (retired with its unreachable field, #2627), `rad0022_tune_pin` (the tune pin is now a typed launcher export), `rad0031_ts_timeline` (diagnostics, deleted after its consumers were checked) and `rad0100_dflash2_fold_kv_rows` (upstream does the same). Their three D/P rows above are therefore closed, not open.

Arrived, with class from this refresh (verified status: the patch's own recorded state; same-pin selected/issued row, output and rollback proof still required for any removal):

| Patch | Purpose | Class | Owner / step | State | Exit and next verification |
| --- | --- | :---: | --- | --- | --- |
| `rad0101_qwen4_whole_expert_split` | Whole-expert split for the Qwen4 layout | H | RUM26/9 | untested | Native per-rank expert ownership declaration; promote or archive after the Qwen4 layout check |
| `rad0102_native_device_weight_tables` | Device-owned native weight tables | H | RUM20/9 | validated | Native one-time device table claim in the context; then the patch is deleted |
| `rad0106_moe_route_observer` | Route observer callback beside `layer_needed` | H | RUM19/9 | validated | Already one generic callback in the remote-MoE plugin table; leaves with the remote-MoE seam (rad0002) |
| `rad0107_gdn_update_scalar_bound` | Scalar anchor bound in the gdn recurrent update | H | RUM43/7 | validated | Upstream correctness/perf fix: offer upstream, delete when its tag carries it |
| `rad0108_gdn_update_scalar_bound_fused_norm` | Same bound for the fused norm and conv variants | H | RUM43/7 | validated | Same exit as rad0107; both go together |

Owner correction (2026-12-15, read against the plans on that date). The Owner / step column above names RUM20/9 for `rad0102` and RUM19/9 for `rad0106`; neither is the live owner. RUM19 is superseded (its remaining execution work moved to RUM25, RUM26, RUM14 and RUM17), and RUM20 is now the serving contraction (Delivery B) with no step that mentions the device tables. `rad0106_moe_route_observer` was implemented and promoted under RHP24 (still pending; evidence `docs/evidence/2026-12-09-rhp24-route-observer`); its exit stays "leaves with the remote-MoE seam (rad0002)". For `rad0102_native_device_weight_tables` the design and the promote-then-select-by-capability proposal are in RUM47 (completed), the declared native device weight-table binding is a step of RUM26, and the exit "native one-time device table claim in the context, then the patch is deleted" has no active plan step: it needs an owner before the next bump.

Tally on the 2.9.0 register: P 4 / D 1 / H 39 / S 0 (44), from the previous P 5 / D 3 / H 35 by closing rad0008 (P), rad0022 and rad0031 (D) and rad0100 (H) and adding the five H arrivals; the class counts are before any row-level reverification. Not yet re-checked against the pin: which of the 35 older H rows upstream has since absorbed; that is the next register pass, run at the next bump.

## Audit of uncomposed packages and rad0103 to rad0105 (2026-12-13)

- On-disk packages under `engines/radiance/patches` that no recipe names: ten were empty `__pycache__` shells of packages already in `patches/archive` (rad0003, rad0005, rad0009, rad0013, rad0039, rad0044, rad0045, rad0065, rad0093, rad0100); removed locally, nothing tracked. rad0062 is archived.
- One real uncomposed package remains: `rad0063_vhead_world_ranks` (vocabulary head cut for any rank count, offline converter tool, status untested). Its three-rank use shipped in November (VTP57); the plan is still pending, so it stays until VTP57 either closes or names a native converter exit.
- rad0103 and rad0104 (Qwen4 tree admission and attention) are archived (abandoned diagnostics, tree programme deprecated). rad0105 (`candidate_recall`) is tracked and composed only by the opt-in experiment `qwen4-candidate-recall`; it is a diagnostic and not part of any production set.
