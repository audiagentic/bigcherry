# Radiance patch-reduction review: inventory, plan dispositions, ranking (2026-12-15)

Objective (owner): extensions over patches, easier bumps. Card-free review of main at the 2.9.0 pin, bigcherry-2.
Sources: `engines/radiance/patches` (64 active, 30 archived), `bigcherry patch-footprint` run on main (51 composed patches, 835 anchor
edits, 797 on upstream files, 105 upstream files), the five pin-bump PRs (#2241 2.5.0, #2335 2.6.0, #2531 2.7.0, #2602 2.8.0,
#2648 2.9.0) read for which patch directories each one changed, and the extension review of 2026-12-06
(`docs/evidence/2026-12-06-radiance-extension-review`), whose classes are reused. Nothing here was run on a card.

## 1. Inventory

64 active patches: 44 in the production set (`serving-core`), 7 composed only into diagnostic sources (rad0004, rad0010, rad0023,
rad0042, rad0043, rad0044, rad0055), 13 in no source (experimental or untested: rad0060, 0063, 0077, 0084, 0085, 0086, 0090, 0091, 0092,
0094, 0095, 0099, 0105). The 44 production patches carry 683 of the 835 anchors. Column "bumps" counts how many of the last five pin
bumps changed that patch directory in the bump PR itself, which is the repair cost the bump paid; it is not the number of conflicts.
Patches newer than the 2.9.0 bump (rad0101, 0102, 0106, 0107, 0108) have no bump history.

"What removes it" names the plan item that would, or `none` when no active plan item does. Class names are the review's
(class 1 move to a plugin, 2 plugin plus a small hook, 3 core with no extension point, 4 delete).

### Handoff and helpers (14 patches, 127 upstream anchors in the composed ones)

| patch | state | composed in | upstream anchors | files | bumps that touched it (of 2.5 to 2.9) | what removes it |
|---|---|---|---|---|---|---|
| rad0002_moe_remote_handoff | validated | production | 46 | 14 | 5 | none (transport and lifecycle: needs a generic routed-expert backend hook upstream) |
| rad0004_moe_remote_diagnostics | diagnostic | diagnostic sources only | 4 | 1 | 0 | none; diagnostic, retire candidate |
| rad0010_routing_evidence | diagnostic | diagnostic sources only | 10 | 2 | 0 | RHP01 (histogram coverage) uses it |
| rad0012_helper_kernel_config | validated | production | 3 | 2 | 0 | RUM26 D2-2B: recorded exception, stays |
| rad0043_expert_stats_protected | diagnostic | diagnostic sources only | 1 | 1 | 0 | none; diagnostic, retire candidate |
| rad0044_expert_route_record_replay | diagnostic | diagnostic sources only | 38 | 16 | 0 | none; diagnostic, route-observer rad0106 covers part |
| rad0046_retained_moe_rows | validated | production | 11 | 7 | 1 | RUM26 (block-FP8 rows retire after quantiser parity gates) |
| rad0091_f1_native_routed_test | untested | no source | 0 | 0 | 0 | RUM19 test seam (experimental, not composed) |
| rad0092_selected_load | untested | no source | 0 | 0 | 1 | RUM14 seam (experimental, not composed) |
| rad0094_f1c_iq8r_host_test | untested | no source | 0 | 0 | 0 | RUM19 test seam (experimental, not composed) |
| rad0101_qwen4_whole_expert_split | validated | production | 4 | 1 | 0 | none (whole-expert split option) |
| rad0102_native_device_weight_tables | validated | production | 9 | 3 | 0 | RUM26 owns the exit (native device weight-table binding) |
| rad0105_candidate_recall | untested | no source | 0 | 0 | 0 | ENG13/14/17 (experimental, not composed) |
| rad0106_moe_route_observer | validated | production | 1 | 1 | 0 | RHP24 extension point; stays |

### TP, collectives and pipelined prefill (21 patches, 227 upstream anchors in the composed ones)

| patch | state | composed in | upstream anchors | files | bumps that touched it (of 2.5 to 2.9) | what removes it |
|---|---|---|---|---|---|---|
| rad0016_vtp14_rank_code_selection | validated | production | 33 | 10 | 3 | none (heterogeneous rank selection; no upstream hook) |
| rad0017_vtp14_n3_shared_rendezvous | validated | production | 10 | 5 | 4 | none (shared rendezvous; plugin collective init possible) |
| rad0018_vtp14_n2_tp_ownership | validated | production | 12 | 10 | 2 | none (per-rank ownership declarations) |
| rad0019_vtp14_n2_tp_ownership_fp8 | validated | production | 15 | 6 | 2 | none (same as 0018) |
| rad0020_vtp14_tp3_pipelined_prefill | validated | production | 11 | 7 | 1 | none |
| rad0021_vtp14_weighted_twoshot_3rank | validated | production | 4 | 3 | 2 | none (A1 class 1: all_reduce rows) |
| rad0023_ar_timeline | validated | diagnostic sources only | 7 | 1 | 1 | none; diagnostic timeline, retire candidate |
| rad0024_ts3_decode | validated | production | 3 | 1 | 1 | none (A1 class 1: all_reduce row) |
| rad0025_multiseq_pipelined_prefill | validated | production | 21 | 7 | 1 | none |
| rad0026_mixed_pipelined_prefill | validated | production | 10 | 4 | 0 | none |
| rad0027_mixed_one_pipelined_prefill | validated | production | 14 | 4 | 1 | none |
| rad0028_rank_consistent_block_drafts | validated | production | 11 | 3 | 3 | none |
| rad0029_rank_own_split | validated | production | 4 | 3 | 0 | none |
| rad0030_int8_pipelined_prefill | validated | production | 6 | 3 | 0 | none |
| rad0032_ts3_duplex | validated | production | 16 | 5 | 1 | none (A1 class 1: all_reduce rows) |
| rad0033_ts3_once | validated | production | 18 | 5 | 1 | none (A1 class 1: all_reduce rows) |
| rad0036_prefill_governor | validated | production | 24 | 10 | 3 | none (scheduler admission hook) |
| rad0063_vhead_world_ranks | untested | no source | 0 | 0 | 0 | VTP57 (experimental, not composed) |
| rad0064_owned_weighted_head | validated | production | 1 | 1 | 0 | VTP57 |
| rad0098_explicit_rank_arch | validated | production | 7 | 1 | 1 | RUM38 ph (explicit rank list) |
| rad0099_allow_mixed_arch | untested | no source | 0 | 0 | 0 | RUM38 ph (experimental, not composed) |

### KV cache and tier (20 patches, 388 upstream anchors in the composed ones)

| patch | state | composed in | upstream anchors | files | bumps that touched it (of 2.5 to 2.9) | what removes it |
|---|---|---|---|---|---|---|
| rad0042_kv_b16_selftest | diagnostic | diagnostic sources only | 24 | 2 | 2 | none; diagnostic, retire candidate |
| rad0048_abi44_kv_contract | validated | production | 25 | 8 | 4 | none (typed KV layout descriptor) |
| rad0049_qwen4exp_e4m3_kv | validated | production | 12 | 5 | 1 | none (A1 class 2: attention rows) |
| rad0050_b16_kv_runtime_contract | validated | production | 18 | 8 | 2 | none |
| rad0051_b16_kv_kernels | validated | production | 44 | 12 | 2 | none (A1 class 2: attn/kv_store rows) |
| rad0052_b16_kv_geometries | validated | production | 23 | 9 | 1 | none (A1 class 2) |
| rad0053_v4_kv_layouts | validated | production | 31 | 14 | 2 | none (A1 class 2) |
| rad0054_attn_prefill_fp8 | validated | production | 23 | 12 | 1 | none (A1 class 2) |
| rad0073_growth_error_status | validated | production | 1 | 1 | 0 | none (upstream correctness fix: offer upstream) |
| rad0074_session_beyond_pool | validated | production | 1 | 1 | 0 | none |
| rad0076_tier_kernels_per_rank | validated | production | 5 | 4 | 2 | none |
| rad0077_aql_karg_shadow | untested | no source | 0 | 0 | 1 | none (experimental, not composed) |
| rad0078_sessions_fresh | validated | production | 5 | 3 | 0 | none |
| rad0079_tier_rebind_lost | validated | production | 7 | 6 | 1 | none (correctness fix: offer upstream) |
| rad0080_tier_host_tokens | validated | production | 28 | 13 | 2 | none |
| rad0081_tier_verify | validated | production | 27 | 13 | 4 | none |
| rad0082_kv_cache_method | validated | production | 79 | 21 | 4 | none (cache policy interface) |
| rad0083_prefix_early_publish | validated | production | 35 | 14 | 2 | none (RSC31 follow-ons) |
| rad0086_tier_tail_attribution | untested | no source | 0 | 0 | 3 | none (experimental) |
| rad0095_stream_keepalive | untested | no source | 0 | 0 | 2 | PING01 (experimental) |

### Diagnostics and recorder (5 patches, 30 upstream anchors in the composed ones)

| patch | state | composed in | upstream anchors | files | bumps that touched it (of 2.5 to 2.9) | what removes it |
|---|---|---|---|---|---|---|
| rad0055_step_phase_trace | validated | diagnostic sources only | 30 | 5 | 2 | none; diagnostic, retire candidate |
| rad0060_ltx2_tp3_linear_declare | diagnostic | no source | 0 | 0 | 0 | LTX03-05 (diagnostic) |
| rad0084_step_time_histogram | untested | no source | 0 | 0 | 1 | MRC09 recorder (experimental) |
| rad0085_recorder | untested | no source | 0 | 0 | 0 | MRC09 recorder (experimental) |
| rad0090_step_probe | untested | no source | 0 | 0 | 1 | MRC09 (experimental) |

### Other (4 patches, 25 upstream anchors in the composed ones)

| patch | state | composed in | upstream anchors | files | bumps that touched it (of 2.5 to 2.9) | what removes it |
|---|---|---|---|---|---|---|
| rad0011_plan_memory | validated | production | 9 | 1 | 0 | RUM36 (extends it) |
| rad0070_managed_native_entry | validated | production | 14 | 4 | 1 | none (managed entry hooks) |
| rad0107_gdn_update_scalar_bound | validated | production | 1 | 1 | 0 | RUM48 bound (done) |
| rad0108_gdn_update_scalar_bound_fused_norm | validated | production | 1 | 1 | 0 | RUM48 (done) |

Group totals (upstream anchors, production patches): handoff 127 (6), TP and collectives 227 (18), KV cache and tier 388 (16),
diagnostics 30 (0), other 25 (4).

## 2. What changed since the 2026-12-06 review

- Production grew 41 to 44: rad0101 (whole-expert split), rad0102 (device weight tables, owner RUM26), rad0106 (route observer, extension point
  of RHP24, stays), rad0107 and rad0108 (RUM48 delta-net bound) were added; rad0022, 0031, 0044/45 (replay split), 0093, 0096, 0097,
  0100 left (archived).
- Done outside the patch set: libr2 deleted, libr3 retired, libr3d-bc down to five rewrite files and 563 lines (RUM32, RUM42 census),
  27B MXFP4 and q4bc/q6 configs retired, IQR overlay folded into libr4d-bc, 13 libr3d-bc rows deleted (RUM32 D3-2).
- Helper facts that change RUM26: the per-layer cost of a handed-off layer is the helper's own weight reads (matrix multiply 75 to 83 us
  of 108 to 117 us on the XTX helpers, near memory bandwidth), not engine code the migration would shorten
  (`docs/design/radiance-handoff-layer-cost.md`, chained-dispatch candidate closed). More engine experts, tp3 (12.7 against 10.8 ms)
  and layer sharding do not help the single stream either (reported to the lead this week). So no active plan item may promise speed
  from helper unification; the case for RUM26 is maintenance only.

## 3. Active plan items against main today

| item | verdict | why |
|---|---|---|
| RUM14 selected-weight materialiser | rewrite | the host half shipped as experimental rad0092 (#2079, not composed); the LTX/C06 acceptance text is historical and LTX TP3 is not enabled. Reduce to one deliverable owned by RUM26 (the helper's loader exit) and drop the C06 criteria. |
| RUM22 DeepSeek IQ2 on the XTX pair | leave, flag | native IQ2 helper execution merged; the open part is the decode NaN canary and the 31.7 s first token. Not patch reduction; stale step list needs the owner's current priority. |
| RUM23 KV quantisation audit | leave, owner decision | RV9811 host guard finished; the report acceptance (supported/refused/unverified per format) has no written report in the tree. Close once the report exists or the owner accepts the guard as the deliverable. |
| RUM26 helpers on the engine's blocks | rewrite | see section 5; steps already ticked or contradicted by later work (D2-2B keeps rad0012's private configuration as a recorded exception; rad0102 exit added) and the performance language must go. |
| RUM31 route completeness | rewrite (small) | depends on RUM26 final path; no new work until then. Lab directory stays parked. |
| RUM32 native libraries unpatched | keep | D2/D3 slices merged; remaining: IQ8R wide row decision, logits_gemm_i8_bc, moe_gather_bf16_bc, the fp8-KV and host-collective rows only a multi-card or engine-recorded fixture reaches. Each needs a window; nothing to close. |
| RUM36 engine-first ownership | rewrite, nearly done | the derivation, per-reservation host-pool budget (#2933), keep-helper-experts-when-all-fit (#2920), facts seam rad0011 (#2788) and heat form (#2935) are merged and Flash-Next converges to engine-first. Left: the acceptance numbers were written for the Qwen4 helper layout, where helpers are now measured slower than no helper (95 against 229 tok/s, `docs/evidence/2026-12-15-qwen4-helper-layouts`), so the 166 tok/s target no longer describes a useful product; and a Flash-Next step that moved 136.1 to 131.0 tok/s when 23.2 switched from fallback to engine-first. Replace the acceptance with the Flash-Next numbers. |
| RUM38 IQR helper on gfx1201 | close (completed) | #2914 gives the helper all of the engine's expert math, #2909 checks the helper's IQR output against a host decode on a card, and the first start and comparison ran on 2090.21.4 (layouts a and b start and serve; KL as the control floor once the comparison script bug was fixed). Result recorded: the helper layout is slower than no helper, so IQR on a helper is a capacity feature only. |
| RUM42 upstream seams for libr3d-bc | keep, low priority | both seams need upstream proposals; nothing started; gain bound is the 1.8 to 2.5 percent Flash-Next gate_up the half-staging extent buys. Harness-measurable (kbench), but the removal is 563 lines of rewrites, not a patch. |
| RUM49 prefix-cache dead sweep crash | already completed | closed 2026-12-10 (#2626) with the 44K-token and 27B-layout repros met (release 2080.2.1, Gate E PASS); a stale active copy had been restored by #2731 and is removed here, so the identity is unique again. |
| RCS08 component ownership lint | keep, unrelated | no patch dependence; created 2026-10-19; owner may close if the lint exists in CI. |
| RCS12 model-constant guard | keep, unrelated | guard exists (static half merged #608); remaining findings are execution-path fixes. |
| RCS27 unit harness | keep, unrelated | harness work; its replacement proof maps patch groups to harness cells and is the right gate for any removal below. |
| RCS30 optional build obligations | close candidate | ngram-helper archived and bc-gfx12 retained; the open conditions are an owner acknowledgment of missing historical raw runs and a Gate E that has since passed on every release. Needs the owner's word on the missing runs, so left open with the note updated. |

Other active items that only cite a patch (RHP01, RHP11, RHP15, RHP24, VTP36 to VTP40, VTP57, VTP60, MEN17, MEN24, RSC20, RSC31, RSC35, MRC09, PWR12,
PWR19, KAB06, LTX03 to LTX05, XDP11, QFP45, RAD08, RAD23, RAD46) are consumers or measurement programmes, not removal plans; none removes a patch,
so they are not touched here. RSC35 names three retired bridge patches (rad0092/0097 history) and needs its own pass.

## 4. Ranking (patch dependence removed per unit of work, and bump cost saved)

No removal below is started and none is opened as a plan item: each needs a harness-measurable expected gain and an owner go-ahead.

| rank | candidate | upstream anchors | bump touches (5 bumps) | work | measurable gate | note |
|---|---|---|---|---|---|---|
| 1 | Delete the diagnostic-only patches (rad0004, 0010, 0023, 0042, 0043, 0044, 0055) after naming each consumer | 114 | 5 | S, card-free | none needed beyond the consumer check | they never ship, so they never blocked a production bump; the saving is the diagnostic sources and `patch-rebase-check --all`. rad0010 is read by RHP01, rad0042/43/44 by VTP44 evidence, rad0055 by radiance-diag. Owner decides which evidence tools stay. |
| 2 | Collective family to all_reduce plugin rows (rad0021, 0024, 0032, 0033, with 0017's init) | 51 | 9 | M to L, gfx1100 and R9700 windows | collective microbench plus VTP31 prefill/decode A/B (time to first token moved 13 to 24 percent when these landed) | class 1; rad0017 was changed on four of five bumps, the most of any TP patch. |
| 3 | KV kernel rows to plugin rows (rad0049, 0051, 0052, 0053, 0054) | 133 | 7 | L, per-format gfx11/gfx12 windows | unit harness and kbench per row; Qwen4/27B KV decode A/B | class 2; keep the packed-layout admission in a small hook. |
| 4 | KV tier and cache method (rad0076, 0079, 0080, 0081, 0082, 0083) | 181 | 15 | L plus an upstream conversation | scheduler and tier soak | highest bump cost in the set (0081 and 0082 on four bumps each) but class 3: it needs an upstream cache-policy hook, not a plugin. Without one it cannot go. |
| 5 | rad0002 hand-off | 46 | 5 (every bump) | L, upstream hook | Gate E and the replay gate | the single patch changed on all five bumps; RUM26 shrinks the helper side but does not remove this patch (transport and lifecycle). No plan item owns an upstream hook for it. |
| 6 | TP ownership and pipelined prefill (rad0016, 0018, 0019, 0020, 0025 to 0030) | 137 | 13 | L | prefill A/B | class 3; no upstream hook exists. |

Never changed by any of the five bumps (production, older than 2.5.0): rad0011, 0012, 0026, 0029, 0030, 0064, 0073, 0074, 0078. These have
never blocked a bump and are the cheapest to keep. rad0073 and rad0079 are correctness fixes (device errors treated as KV pressure; lost tier
rebind) that upstream may want; offering them would remove two patches for the price of two upstream pull requests.

## 5. RUM26: estimate and honest effect

What the migration deletes: the helper's private expert kernels and plumbing, about 965 lines in moe_lane_{front,gemm,quant,reduce,common}
and roughly 1,000 to 1,400 of the 2,455 lines of moe_remote_gpu.h (W4/FP8 runner execution, weight-source discovery, plugin loading),
plus the format tables in moe_backend.h and experts.cpp: about 2,000 to 2,500 lines. It also lets rad0012 and rad0102 go (anchors 3 and 1
upstream) and removes the helper's own layout and tuning code, so an engine kernel or layout improvement reaches the helper.

Work: L, five to eight slices, each with a card window on gfx1100 and gfx1030 (the XTX helpers already run the engine's GEMM; the open
parts are W4 on the tail card and the activation, scatter and reduce steps). Hard gate already measured: on gfx1030 the private W4
many-row kernels are 3.3 to 5.2 times faster than libr2d's row at 64 rows and above, and outputs differed at 1024 and 256 rows; so the W4
row has to be ported into libr2d-bc first, which is RUM25.

Effect on the 108 to 117 us per layer call: none expected. 75 to 83 us of it is the helper matrix multiply and it already runs the engine's
row near memory bandwidth on the XTX cards; the rest is pickup (10 to 18 us) and small kernels (activation quantise, scatter, reduce) that
the native block fuses differently but which the helper's prequeue path already shortens. Moving them onto Ctx issue could cost the
prequeue's launch savings as easily as gain a fused kernel: bound it at plus or minus 10 us a layer, unmeasured. RUM26 is a maintenance and
duplication project, and its acceptance should say that and gate on no regression, not on speed.

## 6. Plan edits made with this review

Planning MCP, no new items: RUM38 closed with validation text; RUM26, RUM36, RUM14, RUM31 and RCS30 notes updated as in section 3; the stale active copy of the completed RUM49 removed.
