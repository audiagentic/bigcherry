# Radiance 2.12 patch audit

Of the 73 packages at preflight, 68 remain in the catalog. The [five archived candidates](README.md#port-checkpoint) await device comparisons. The new parser test and the GLM10 experiment from main bring the catalog to 70. All 70 applied cleanly at `45bdf760`. All 20 named experiments passed composition checks, including the four decode arms and mixed architecture arm on the native source.

Each link opens the package implementation. The table identifies one integration point and edit per package. Dependency IDs omit the rad prefix and leading zeros. Keep the listed local behavior in its current selection during qualification. The positive and refusal cases below describe outstanding runtime checks. A clean application alone covers neither.

## Remote experts

Replay fixed routes and compare helper output with native output. Exercise empty routes, stale generations, protected counters and a disabled observer.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0002_moe_remote_handoff`](../../../engines/radiance/patches/rad0002_moe_remote_handoff/patch.py) | `arch/common/rad_block_moe_q.h` | `bc-remote-adopt-moe` | 70 |
| [`rad0004_moe_remote_diagnostics`](../../../engines/radiance/patches/rad0004_moe_remote_diagnostics/patch.py) | `arch/common/rad_block_moe_q.h` | `diag-include` | 2 |
| [`rad0010_routing_evidence`](../../../engines/radiance/patches/rad0010_routing_evidence/patch.py) | `core/runtime/ctx.cpp` | `include-routing-evidence` | — |
| [`rad0043_expert_stats_protected`](../../../engines/radiance/patches/rad0043_expert_stats_protected/patch.py) | `core/engine.cpp` | `xstats-map-protected-experts` | — |
| [`rad0044_expert_route_record_replay`](../../../engines/radiance/patches/rad0044_expert_route_record_replay/patch.py) | `core/rad_core.h` | `rr-config-rp-config` | — |
| [`rad0091_f1_native_routed_test`](../../../engines/radiance/patches/rad0091_f1_native_routed_test/patch.py) | `tests/f1_native_routed_test.cpp` | `f1-native-test` | — |
| [`rad0106_moe_route_observer`](../../../engines/radiance/patches/rad0106_moe_route_observer/patch.py) | `abi/bc_moe_remote.h` | `route-observer-abi-field` | 2 |
| [`rad0111_moe_route_report_opt_out`](../../../engines/radiance/patches/rad0111_moe_route_report_opt_out/patch.py) | `arch/common/rad_block_moe_q.h` | `route-report-flag` | — |

## Admission and lifecycle

Measure, start, drain and restart by name. Reject stale admission, oversized sessions and invalid growth. Check client disconnect and idle streams.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0011_plan_memory`](../../../engines/radiance/patches/rad0011_plan_memory/patch.py) | `core/engine_bringup.cpp` | `include-bc-plan-memory` | 70 |
| [`rad0070_managed_native_entry`](../../../engines/radiance/patches/rad0070_managed_native_entry/patch.py) | `core/CMakeLists.txt` | `link-bc-serving` | — |
| [`rad0073_growth_error_status`](../../../engines/radiance/patches/rad0073_growth_error_status/patch.py) | `core/sched/scheduler.cpp` | `running-growth-status` | — |
| [`rad0074_session_beyond_pool`](../../../engines/radiance/patches/rad0074_session_beyond_pool/patch.py) | `core/engine_bringup.cpp` | `kv-capacity-report` | — |
| [`rad0078_sessions_fresh`](../../../engines/radiance/patches/rad0078_sessions_fresh/patch.py) | `core/server/front.h` | `sessions-fresh-decl` | — |
| [`rad0095_stream_keepalive`](../../../engines/radiance/patches/archive/rad0095_stream_keepalive/patch.py) | `core/rad_core.h` | `stream-keepalive-0` | — |

## Rank ownership

Compare rank totals, offsets and selected kernels with the container. Exercise zero shares, mismatched code objects, invalid scale boundaries and non-divisible heads.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0016_vtp14_rank_code_selection`](../../../engines/radiance/patches/rad0016_vtp14_rank_code_selection/patch.py) | `core/rad_core.h` | `n1-config` | — |
| [`rad0017_vtp14_n3_shared_rendezvous`](../../../engines/radiance/patches/rad0017_vtp14_n3_shared_rendezvous/patch.py) | `core/runtime/ctx.cpp` | `n3-collective-lane-normal-priority` | 16 |
| [`rad0018_vtp14_n2_tp_ownership`](../../../engines/radiance/patches/rad0018_vtp14_n2_tp_ownership/patch.py) | `abi/rad_builder.h` | `n2-ctx-field` | 16 |
| [`rad0019_vtp14_n2_tp_ownership_fp8`](../../../engines/radiance/patches/rad0019_vtp14_n2_tp_ownership_fp8/patch.py) | `arch/qwen35_fp8/qwen35_fp8.cpp` | `n2f-optin` | 18 |
| [`rad0029_rank_own_split`](../../../engines/radiance/patches/rad0029_rank_own_split/patch.py) | `core/mem/vram_budget.h` | `own-spare-decl` | 28 |
| [`rad0060_ltx2_tp3_linear_declare`](../../../engines/radiance/patches/rad0060_ltx2_tp3_linear_declare/patch.py) | `arch/ltx2/bc_ltx_tp3_c01.h` | `ltx-c01-shard-header` | — |
| [`rad0063_vhead_world_ranks`](../../../engines/radiance/patches/rad0063_vhead_world_ranks/patch.py) | `tools/vhead.py` | `vhead-helpers` | — |
| [`rad0064_owned_weighted_head`](../../../engines/radiance/patches/rad0064_owned_weighted_head/patch.py) | `arch/qwen35_fp8/qwen35_fp8.cpp` | `owned-vhead` | 19 |
| [`rad0092_selected_load`](../../../engines/radiance/patches/archive/rad0092_selected_load/patch.py) | `core/engine_load.cpp` | `f2-core-engine_load.cpp-0` | — |
| [`rad0094_f1c_iq8r_host_test`](../../../engines/radiance/patches/rad0094_f1c_iq8r_host_test/patch.py) | `tests/f1c_iq8r_test.cpp` | `f1c-iq8r-test` | — |
| [`rad0098_explicit_rank_arch`](../../../engines/radiance/patches/rad0098_explicit_rank_arch/patch.py) | `core/fleet/fleet.cpp` | `rank-arch-overload` | 16 |
| [`rad0099_allow_mixed_arch`](../../../engines/radiance/patches/rad0099_allow_mixed_arch/patch.py) | `core/rad_core.h` | `mixed-arch-field` | 16, 98 |
| [`rad0101_qwen4_whole_expert_split`](../../../engines/radiance/patches/rad0101_qwen4_whole_expert_split/patch.py) | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | `expert-split-include` | 2 |
| [`rad0102_native_device_weight_tables`](../../../engines/radiance/patches/rad0102_native_device_weight_tables/patch.py) | `core/runtime/ctx.h` | `declare-device-table-claim` | — |

## TP3 pipeline

Compare serial and pipelined decode and interleaved prefill. Stress uneven ranks and ensure cancellation or an empty rank cannot strand a rendezvous.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0020_vtp14_tp3_pipelined_prefill`](../../../engines/radiance/patches/rad0020_vtp14_tp3_pipelined_prefill/patch.py) | `abi/rad_builder.h` | `pipe-ctx-fields` | 19 |
| [`rad0021_vtp14_weighted_twoshot_3rank`](../../../engines/radiance/patches/rad0021_vtp14_weighted_twoshot_3rank/patch.py) | `kernelcommon/rad_ar_entry.h` | `ts3w-settle` | 17 |
| [`rad0024_ts3_decode`](../../../engines/radiance/patches/rad0024_ts3_decode/patch.py) | `kernelcommon/rad_ar_entry.h` | `ts3d-handoff` | 21 |
| [`rad0025_multiseq_pipelined_prefill`](../../../engines/radiance/patches/rad0025_multiseq_pipelined_prefill/patch.py) | `abi/rad_runtime.h` | `msp-abi` | 20 |
| [`rad0026_mixed_pipelined_prefill`](../../../engines/radiance/patches/rad0026_mixed_pipelined_prefill/patch.py) | `core/runtime/ctx.cpp` | `mxp-key` | 25 |
| [`rad0027_mixed_one_pipelined_prefill`](../../../engines/radiance/patches/rad0027_mixed_one_pipelined_prefill/patch.py) | `arch/qwen35_fp8/qwen35_fp8.cpp` | `mx1-field` | 26 |
| [`rad0030_int8_pipelined_prefill`](../../../engines/radiance/patches/rad0030_int8_pipelined_prefill/patch.py) | `arch/common/rad_block_mlp_q.h` | `iq8r-mlp-fold-input-scale` | 29 |
| [`rad0032_ts3_duplex`](../../../engines/radiance/patches/rad0032_ts3_duplex/patch.py) | `libr4d/r4d_rows.cpp` | `ts3p-values` | 24 |
| [`rad0033_ts3_once`](../../../engines/radiance/patches/rad0033_ts3_once/patch.py) | `libr4d/r4d_rows.cpp` | `ts3o-axis-ar` | 32 |
| [`rad0036_prefill_governor`](../../../engines/radiance/patches/rad0036_prefill_governor/patch.py) | `core/CMakeLists.txt` | `scheduling-cmake` | — |
| [`rad0128_glm10_pipelined_prefill`](../../../engines/radiance/patches/rad0128_glm10_pipelined_prefill/patch.py) | `arch/museglimmer/rad_museglimmer_pipeline.h` | `glm10-pipeline-file` | 20, 27, 30, 52, 121 |

## Draft and parser

Compare position-wise acceptance and tool calls at one and eight requests. Reject malformed channel transitions and verify newline preservation and rank agreement.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0028_rank_consistent_block_drafts`](../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/patch.py) | `arch/common/rad_block_dflash2.h` | `rcd-wire` | 27 |
| [`rad0105_candidate_recall`](../../../engines/radiance/patches/rad0105_candidate_recall/patch.py) | `core/engine.cpp` | `eng14-matched-target` | — |
| [`rad0120_glm03_kvfirst`](../../../engines/radiance/patches/rad0120_glm03_kvfirst/patch.py) | `core/config.cpp` | `glm03-help` | 18, 19 |
| [`rad0121_glm04_museglimmer_owned`](../../../engines/radiance/patches/rad0121_glm04_museglimmer_owned/patch.py) | `arch/museglimmer/museglimmer.cpp` | `glm04-optin` | 18, 19, 120 |
| [`rad0129_muse_newline_test`](../../../engines/radiance/patches/rad0129_muse_newline_test/patch.py) | `tests/chatparse_test.cpp` | `bc-muse-newline-test` | — |

## KV and prefix cache

Replay cold and warm requests across host spill and promotion. Check missing blocks, invalid pitches and mid-step reset with early publication enabled.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0048_abi44_kv_contract`](../../../engines/radiance/patches/rad0048_abi44_kv_contract/patch.py) | `abi/rad_builder.h` | `abi44-string-header` | 25 |
| [`rad0049_qwen4exp_e4m3_kv`](../../../engines/radiance/patches/rad0049_qwen4exp_e4m3_kv/patch.py) | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | `q4-native-e4m3-geometry` | 48 |
| [`rad0050_b16_kv_runtime_contract`](../../../engines/radiance/patches/rad0050_b16_kv_runtime_contract/patch.py) | `tests/bc_b16_kv_runtime_test.cpp` | `b16-core-fixture` | 48 |
| [`rad0051_b16_kv_kernels`](../../../engines/radiance/patches/rad0051_b16_kv_kernels/patch.py) | `libr4d/r4d_b16_kv.h` | `b16-traits-and-codecs` | 49, 50 |
| [`rad0052_b16_kv_geometries`](../../../engines/radiance/patches/rad0052_b16_kv_geometries/patch.py) | `arch/museglimmer/museglimmer.cpp` | `b16-muse-groups` | 51 |
| [`rad0076_tier_kernels_per_rank`](../../../engines/radiance/patches/rad0076_tier_kernels_per_rank/patch.py) | `core/runtime/tierexec.h` | `tier-rank-decl` | 16 |
| [`rad0079_tier_rebind_lost`](../../../engines/radiance/patches/rad0079_tier_rebind_lost/patch.py) | `core/mem/kvtier.h` | `rebind-lost-field` | — |
| [`rad0080_tier_host_tokens`](../../../engines/radiance/patches/rad0080_tier_host_tokens/patch.py) | `core/mem/prefix.h` | `host-tokens-at-decl` | — |
| [`rad0081_tier_verify`](../../../engines/radiance/patches/rad0081_tier_verify/patch.py) | `core/config.cpp` | `tier-verify-config-1` | 76, 79, 80 |
| [`rad0082_kv_cache_method`](../../../engines/radiance/patches/rad0082_kv_cache_method/patch.py) | `core/CMakeLists.txt` | `kv-cache-cmakelists-txt-1` | 70, 79, 80, 81 |
| [`rad0083_prefix_early_publish`](../../../engines/radiance/patches/rad0083_prefix_early_publish/patch.py) | `core/rad_core.h` | `early-publish-rad-core-h-1` | 82 |
| [`rad0086_tier_tail_attribution`](../../../engines/radiance/patches/archive/rad0086_tier_tail_attribution/patch.py) | `core/mem/kvtier.h` | `tail-0-0` | 85 |

## Diagnostics

Compare trace events and histogram counts with actual steps. Replay the shadow argument path, check wire version rejection and verify disabled tracing leaves output unchanged.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0055_step_phase_trace`](../../../engines/radiance/patches/rad0055_step_phase_trace/patch.py) | `core/runtime/ctx.h` | `phase-header` | 70 |
| [`rad0077_aql_karg_shadow`](../../../engines/radiance/patches/rad0077_aql_karg_shadow/patch.py) | `core/rad_core.h` | `karg-shadow-config` | — |
| [`rad0084_step_time_histogram`](../../../engines/radiance/patches/rad0084_step_time_histogram/patch.py) | `core/sched/scheduler.h` | `step-hist-scheduler-h-1` | 82, 83 |
| [`rad0085_recorder`](../../../engines/radiance/patches/rad0085_recorder/patch.py) | `core/CMakeLists.txt` | `recorder-cmake` | 84 |

## Compute kernels

Check winning rows and output hashes for decode, prefill and tails. Compare chained and direct launches, unsupported shapes and ordered packets under soak.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0107_gdn_update_no_spill`](../../../engines/radiance/patches/rad0107_gdn_update_no_spill/patch.py) | `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | `gdn-update-anchor-bound-no-spill` | — |
| [`rad0109_qkv_multi_group_256`](../../../engines/radiance/patches/rad0109_qkv_multi_group_256/patch.py) | `arch/common/rad_block_attn_gated_q.h` | `qkv-multi-attn-guard` | — |
| [`rad0112_int8_kpar_launch`](../../../engines/radiance/patches/rad0112_int8_kpar_launch/patch.py) | `libr4d/r4d_gemm_i8a8.hip` | `i8-kpar-waves-gfx1201` | — |
| [`rad0114_chain_beyond_upstream`](../../../engines/radiance/patches/rad0114_chain_beyond_upstream/patch.py) | `core/device/aql.cpp` | `aql-peer-keep` | — |
| [`rad0115_moe_down_tiles`](../../../engines/radiance/patches/rad0115_moe_down_tiles/patch.py) | `libr4d/r4d_moe.hip` | `moe-down-g2` | — |
| [`rad0116_kpar2_unchained_only`](../../../engines/radiance/patches/rad0116_kpar2_unchained_only/patch.py) | `libr4d/r4d_gemm_i8a8.hip` | `kpar2-unchained-only` | — |
| [`rad0119_qsa_score_row_libr3d`](../../../engines/radiance/patches/rad0119_qsa_score_row_libr3d/patch.py) | `libgeneric/gen_rows.cpp` | `qsa-score-generic-off` | — |

## Nano

Start at TP1, then compare fixed ownership TP3 arms. Check mixed cache and sparse scores, invalid head assignments and absent draft weights.

| Retained package | Integration point | Edit | Requires |
|---|---|---|---|
| [`rad0125_nck05_ownership`](../../../engines/radiance/patches/rad0125_nck05_ownership/patch.py) | `arch/common/rad_arch.h` | `nck05-fields` | 120 |
| [`rad0126_nck06_nemochonk`](../../../engines/radiance/patches/rad0126_nck06_nemochonk/patch.py) | `arch/mistrallarge5/mistrallarge5.cpp` | `nck06-header` | 125, 64 |
| [`rad0127_nck04_sparse_i8`](../../../engines/radiance/patches/rad0127_nck04_sparse_i8/patch.py) | `arch/mistrallarge5/mistrallarge5.cpp` | `nck04-probe` | 126, 48 |
