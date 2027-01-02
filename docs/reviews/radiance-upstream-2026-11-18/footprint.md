# radiance patch footprint — 2.14.0

Upstream pin: `9de96b5faed138c869a36611e8f269d229454c4c`.

64 composed patches; **967 anchor edits** (962 upstream, 5 on patch-created files; 970 expected match sites); 997 total edits, 30 in created files; 128 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0056_b16i8_kv` | 29 | 6 | 99 | 99 | 105 | 10177 | 149514 |
| `rad0082_kv_cache_method` | 19 | 1 | 87 | 87 | 88 | 11066 | 23083 |
| `rad0126_nck06_nemochonk` | 10 | 0 | 59 | 59 | 59 | 3594 | 17053 |
| `rad0002_moe_remote_handoff` | 12 | 0 | 42 | 42 | 42 | 2362 | 3805 |
| `rad0044_expert_route_record_replay` | 16 | 0 | 39 | 39 | 39 | 3156 | 41666 |
| `rad0127_nck04_sparse_i8` | 6 | 0 | 38 | 38 | 38 | 2105 | 5882 |
| `rad0016_vtp14_rank_code_selection` | 10 | 5 | 34 | 34 | 39 | 5373 | 51250 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 5156 | 15812 |
| `rad0081_tier_verify` | 13 | 1 | 29 | 29 | 30 | 8712 | 11594 |
| `rad0080_tier_host_tokens` | 12 | 0 | 25 | 25 | 25 | 2373 | 7375 |
| `rad0083_prefix_early_publish` | 13 | 0 | 25 | 25 | 25 | 1890 | 10778 |
| `rad0036_prefill_governor` | 10 | 0 | 24 | 24 | 24 | 5927 | 28914 |
| `rad0140_rsc61_xp_idle` | 8 | 0 | 22 | 22 | 22 | 4684 | 17103 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3731 | 8700 |
| `rad0143_rsc61_kv_on_step` | 7 | 1 | 16 | 16 | 17 | 1558 | 7160 |
| `rad0144_rsc53_experts_first` | 8 | 0 | 16 | 16 | 16 | 1166 | 30814 |
| `rad0048_abi44_kv_contract` | 7 | 1 | 16 | 16 | 17 | 690 | 7870 |
| `rad0121_glm04_museglimmer_owned` | 2 | 0 | 14 | 14 | 14 | 2217 | 4618 |
| `rad0130_context_defaults` | 4 | 0 | 14 | 11 | 14 | 918 | 8099 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 593 | 3634 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 1 | 13 | 13 | 14 | 3268 | 7687 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 13 | 13 | 13 | 2689 | 10282 |
| `rad0132_tier_empty_leader` | 4 | 1 | 12 | 12 | 13 | 3160 | 3907 |
| `rad0153_rsc69_draft_vocab_spans` | 6 | 1 | 12 | 12 | 13 | 1455 | 4180 |
| `rad0018_vtp14_n2_tp_ownership` | 10 | 1 | 12 | 12 | 13 | 939 | 13414 |
| `rad0128_glm10_pipelined_prefill` | 2 | 1 | 12 | 12 | 13 | 749 | 30481 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 8 | 1 | 11 | 11 | 12 | 810 | 4755 |
| `rad0155_expert_split` | 6 | 0 | 10 | 10 | 10 | 3966 | 4642 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0028_rank_consistent_block_drafts` | 3 | 1 | 10 | 10 | 11 | 884 | 4569 |
| `rad0151_admission_wake` | 3 | 0 | 10 | 10 | 10 | 793 | 1440 |
| `rad0149_eng22_rank_choices` | 2 | 0 | 10 | 10 | 10 | 687 | 1188 |
| `rad0150_rum79_exchange_park` | 2 | 1 | 10 | 10 | 11 | 499 | 3044 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0011_plan_memory` | 1 | 2 | 10 | 10 | 12 | 425 | 28570 |
| `rad0120_glm03_kvfirst` | 2 | 0 | 9 | 8 | 9 | 2000 | 3451 |
| `rad0076_tier_kernels_per_rank` | 4 | 0 | 9 | 8 | 9 | 1184 | 2510 |
| `rad0134_device_band_gate` | 5 | 0 | 9 | 9 | 9 | 612 | 7735 |
| `rad0074_session_beyond_pool` | 8 | 0 | 9 | 9 | 9 | 469 | 6605 |
| `rad0102_native_device_weight_tables` | 3 | 0 | 9 | 9 | 9 | 437 | 4312 |
| `rad0138_stream_reload` | 1 | 0 | 8 | 8 | 8 | 601 | 4831 |
| `rad0125_nck05_ownership` | 1 | 0 | 8 | 8 | 8 | 553 | 1866 |
| `rad0142_draft_window_default` | 7 | 0 | 7 | 7 | 7 | 1294 | 5533 |
| `rad0152_rum79_queue_pick` | 3 | 0 | 7 | 7 | 7 | 898 | 2004 |
| `rad0079_tier_rebind_lost` | 6 | 0 | 7 | 7 | 7 | 467 | 1761 |
| `rad0098_explicit_rank_arch` | 1 | 0 | 6 | 6 | 6 | 687 | 1672 |
| `rad0017_vtp14_n3_shared_rendezvous` | 3 | 3 | 5 | 5 | 8 | 538 | 13714 |
| `rad0078_sessions_fresh` | 3 | 0 | 5 | 5 | 5 | 415 | 1875 |
| `rad0073_growth_error_status` | 3 | 0 | 5 | 5 | 5 | 364 | 5880 |
| `rad0101_qwen4_whole_expert_split` | 1 | 0 | 4 | 4 | 4 | 1040 | 2500 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0112_int8_kpar_launch` | 1 | 0 | 4 | 4 | 4 | 289 | 662 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0136_prefill_loan_return` | 3 | 0 | 3 | 3 | 3 | 513 | 904 |
| `rad0137_helper_code_preload` | 1 | 0 | 3 | 3 | 3 | 267 | 1169 |
| `rad0146_rsc63_table_direct` | 1 | 0 | 2 | 2 | 2 | 392 | 1434 |
| `rad0030_int8_pipelined_prefill` | 1 | 0 | 2 | 2 | 2 | 248 | 222 |
| `rad0115_moe_down_tiles` | 1 | 0 | 2 | 2 | 2 | 91 | 88 |
| `rad0111_moe_route_report_opt_out` | 1 | 0 | 2 | 2 | 2 | 86 | 341 |
| `rad0064_owned_weighted_head` | 1 | 0 | 1 | 1 | 1 | 591 | 878 |
| `rad0107_gdn_update_no_spill` | 1 | 0 | 1 | 1 | 1 | 89 | 513 |
| `rad0116_kpar2_unchained_only` | 1 | 0 | 1 | 1 | 1 | 82 | 87 |
| `rad0043_expert_stats_protected` | 1 | 0 | 1 | 1 | 1 | 76 | 1910 |
| `rad0119_qsa_score_row_libr3d` | 1 | 0 | 1 | 1 | 1 | 51 | 68 |

## Upstream files (ranked by number of anchoring patches)

| Upstream file | Patches | Anchors | Anchor bytes | Patch IDs |
| --- | ---: | ---: | ---: | --- |
| `core/engine_bringup.cpp` | 18 | 54 | 4425 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0029_rank_own_split`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0074_session_beyond_pool`, `rad0126_nck06_nemochonk`, `rad0130_context_defaults`, `rad0134_device_band_gate`, `rad0142_draft_window_default`, `rad0143_rsc61_kv_on_step`, `rad0144_rsc53_experts_first`, `rad0150_rum79_exchange_park`, `rad0155_expert_split` |
| `core/config.cpp` | 13 | 19 | 1363 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0120_glm03_kvfirst`, `rad0130_context_defaults`, `rad0142_draft_window_default`, `rad0144_rsc53_experts_first` |
| `core/engine.cpp` | 11 | 48 | 5389 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record_replay`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0140_rsc61_xp_idle`, `rad0143_rsc61_kv_on_step` |
| `tests/config_test.cpp` | 10 | 13 | 1820 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0130_context_defaults`, `rad0144_rsc53_experts_first` |
| `core/rad_core.h` | 10 | 12 | 1159 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0130_context_defaults`, `rad0144_rsc53_experts_first` |
| `tests/mem_test.cpp` | 9 | 37 | 7064 | `rad0076_tier_kernels_per_rank`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step`, `rad0144_rsc53_experts_first` |
| `core/runtime/ctx.cpp` | 8 | 44 | 5505 | `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables`, `rad0152_rum79_queue_pick` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 8 | 32 | 4225 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv`, `rad0064_owned_weighted_head` |
| `arch/common/rad_arch.h` | 8 | 30 | 4650 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0056_b16i8_kv`, `rad0120_glm03_kvfirst`, `rad0121_glm04_museglimmer_owned`, `rad0125_nck05_ownership`, `rad0153_rsc69_draft_vocab_spans` |
| `tests/sched_test.cpp` | 8 | 10 | 502 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return`, `rad0142_draft_window_default`, `rad0151_admission_wake` |
| `core/sched/scheduler.cpp` | 7 | 29 | 4843 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return`, `rad0151_admission_wake` |
| `arch/common/rad_block_moe_q.h` | 6 | 26 | 1833 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0044_expert_route_record_replay`, `rad0111_moe_route_report_opt_out`, `rad0126_nck06_nemochonk`, `rad0155_expert_split` |
| `arch/common/rad_block_attn_gated_q.h` | 6 | 12 | 3498 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0056_b16i8_kv` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 5 | 14 | 5169 | `rad0002_moe_remote_handoff`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0056_b16i8_kv`, `rad0101_qwen4_whole_expert_split`, `rad0155_expert_split` |
| `core/sched/scheduler.h` | 5 | 12 | 719 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0151_admission_wake` |
| `tests/sched_fakes.h` | 5 | 7 | 962 | `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return` |
| `core/engine_kv.cpp` | 5 | 6 | 1329 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step` |
| `core/runtime/tierexec.cpp` | 4 | 18 | 3765 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step` |
| `arch/common/rad_block_dflash2.h` | 4 | 13 | 1509 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv`, `rad0153_rsc69_draft_vocab_spans` |
| `arch/common/rad_block_gdn_q.h` | 4 | 12 | 4443 | `rad0018_vtp14_n2_tp_ownership`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `core/runtime/ctx.h` | 4 | 12 | 764 | `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables`, `rad0140_rsc61_xp_idle` |
| `core/build/rad_builder.cpp` | 4 | 8 | 855 | `rad0016_vtp14_rank_code_selection`, `rad0056_b16i8_kv`, `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `core/server/dashboard.cpp` | 4 | 5 | 643 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/CMakeLists.txt` | 4 | 4 | 281 | `rad0036_prefill_governor`, `rad0055_step_phase_trace`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `core/engine_priv.h` | 4 | 4 | 237 | `rad0074_session_beyond_pool`, `rad0082_kv_cache_method`, `rad0140_rsc61_xp_idle`, `rad0143_rsc61_kv_on_step` |
| `core/server/bridges.h` | 4 | 4 | 1034 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/server/iface.h` | 4 | 4 | 1111 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `tests/CMakeLists.txt` | 4 | 4 | 62 | `rad0048_abi44_kv_contract`, `rad0056_b16i8_kv`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `arch/museglimmer/museglimmer.cpp` | 3 | 26 | 2184 | `rad0056_b16i8_kv`, `rad0121_glm04_museglimmer_owned`, `rad0128_glm10_pipelined_prefill` |
| `core/sched/mem_iface.h` | 3 | 19 | 1948 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/device/aql.cpp` | 3 | 16 | 1662 | `rad0137_helper_code_preload`, `rad0138_stream_reload`, `rad0152_rum79_queue_pick` |
| `core/mem/kvtier.h` | 3 | 14 | 2123 | `rad0079_tier_rebind_lost`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/mem/prefix.h` | 3 | 14 | 932 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/place/planner.cpp` | 3 | 9 | 610 | `rad0002_moe_remote_handoff`, `rad0134_device_band_gate`, `rad0144_rsc53_experts_first` |
| `core/runtime/tierexec.h` | 3 | 8 | 1094 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0143_rsc61_kv_on_step` |
| `abi/rad_builder.h` | 3 | 7 | 147 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `core/engine.h` | 3 | 7 | 350 | `rad0002_moe_remote_handoff`, `rad0149_eng22_rank_choices`, `rad0150_rum79_exchange_park` |
| `core/runtime/issue.cpp` | 3 | 7 | 434 | `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `tests/arch_test.cpp` | 3 | 7 | 324 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 256 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `arch/common/rad_block_mlp_q.h` | 3 | 5 | 750 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `core/sched/metrics_common.h` | 3 | 4 | 443 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0083_prefix_early_publish` |
| `arch/mistrallarge5/mistrallarge5.cpp` | 2 | 23 | 1242 | `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `arch/mistrallarge5/rad_block_sdsa.h` | 2 | 17 | 1126 | `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `core/fleet/fleet.cpp` | 2 | 14 | 1001 | `rad0070_managed_native_entry`, `rad0098_explicit_rank_arch` |
| `core/server/metrics.cpp` | 2 | 6 | 1923 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `tests/place_test.cpp` | 2 | 6 | 411 | `rad0134_device_band_gate`, `rad0140_rsc61_xp_idle` |
| `libr4d/r4d_gemm_i8a8.hip` | 2 | 5 | 371 | `rad0112_int8_kpar_launch`, `rad0116_kpar2_unchained_only` |
| `abi/rad_op_schemas.h` | 2 | 4 | 230 | `rad0044_expert_route_record_replay`, `rad0126_nck06_nemochonk` |
| `arch/common/rad_linear.h` | 2 | 3 | 394 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill` |
| `arch/qwen4exp_fp8/rad_block_mtp_hc.h` | 2 | 3 | 318 | `rad0002_moe_remote_handoff`, `rad0153_rsc69_draft_vocab_spans` |
| `core/place/mover.h` | 2 | 3 | 192 | `rad0074_session_beyond_pool`, `rad0140_rsc61_xp_idle` |
| `core/place/planner.h` | 2 | 3 | 197 | `rad0134_device_band_gate`, `rad0144_rsc53_experts_first` |
| `core/server/metrics.h` | 2 | 3 | 963 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_rows.cpp` | 2 | 3 | 141 | `rad0056_b16i8_kv`, `rad0127_nck04_sparse_i8` |
| `abi/rad_runtime.h` | 2 | 2 | 93 | `rad0025_multiseq_pipelined_prefill`, `rad0044_expert_route_record_replay` |
| `arch/mistrallarge5/rad_block_ml5_mtp.h` | 2 | 2 | 198 | `rad0126_nck06_nemochonk`, `rad0153_rsc69_draft_vocab_spans` |
| `core/engine_server.cpp` | 2 | 2 | 592 | `rad0002_moe_remote_handoff`, `rad0132_tier_empty_leader` |
| `core/mem/vram_budget.h` | 2 | 2 | 302 | `rad0029_rank_own_split`, `rad0144_rsc53_experts_first` |
| `libgeneric/gen_rows.cpp` | 2 | 2 | 127 | `rad0044_expert_route_record_replay`, `rad0119_qsa_score_row_libr3d` |
| `tests/arch_fakes.h` | 2 | 2 | 112 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay` |
| `tests/museglimmer_test.cpp` | 2 | 2 | 34 | `rad0056_b16i8_kv`, `rad0128_glm10_pipelined_prefill` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 1 | 17 | 2315 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_latent_moe.h` | 1 | 16 | 699 | `rad0126_nck06_nemochonk` |
| `libr4d/r4d_attn_mqa_sparse_h256.hip` | 1 | 16 | 1039 | `rad0127_nck04_sparse_i8` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 1 | 11 | 856 | `rad0056_b16i8_kv` |
| `core/runtime/xprefetch.cpp` | 1 | 9 | 3302 | `rad0140_rsc61_xp_idle` |
| `core/engine_draft.cpp` | 1 | 8 | 572 | `rad0149_eng22_rank_choices` |
| `core/plugin/select.cpp` | 1 | 8 | 1550 | `rad0016_vtp14_rank_code_selection` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 1 | 7 | 844 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_gdp.h` | 1 | 6 | 298 | `rad0126_nck06_nemochonk` |
| `core/plugin/loader.cpp` | 1 | 6 | 1031 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 6 | 1249 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_router.hip` | 1 | 5 | 465 | `rad0044_expert_route_record_replay` |
| `arch/common/rad_block_dflash1.h` | 1 | 4 | 557 | `rad0153_rsc69_draft_vocab_spans` |
| `arch/common/rad_block_hc.h` | 1 | 4 | 166 | `rad0002_moe_remote_handoff` |
| `core/kvstream/stage.cpp` | 1 | 4 | 779 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 136 | `rad0070_managed_native_entry` |
| `kernelcommon/rad_gpu_shapes.h` | 1 | 4 | 164 | `rad0056_b16i8_kv` |
| `libref/ref_attn.cpp` | 1 | 4 | 452 | `rad0056_b16i8_kv` |
| `libref/ref_sdsa.cpp` | 1 | 4 | 137 | `rad0127_nck04_sparse_i8` |
| `core/mem/kv.cpp` | 1 | 3 | 407 | `rad0056_b16i8_kv` |
| `core/runtime/xp_state.h` | 1 | 3 | 630 | `rad0140_rsc61_xp_idle` |
| `core/server/front.cpp` | 1 | 3 | 285 | `rad0078_sessions_fresh` |
| `libr4d/r4d_model_bf16.hip` | 1 | 3 | 120 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe_mxfp4.hip` | 1 | 3 | 332 | `rad0126_nck06_nemochonk` |
| `tests/abi_layout_test.cpp` | 1 | 3 | 100 | `rad0048_abi44_kv_contract` |
| `arch/hyv4flash/hyv4flash_moe.h` | 1 | 2 | 181 | `rad0155_expert_split` |
| `core/diag/checks.cpp` | 1 | 2 | 149 | `rad0074_session_beyond_pool` |
| `core/engine_load.cpp` | 1 | 2 | 95 | `rad0002_moe_remote_handoff` |
| `core/format/table_copy.cpp` | 1 | 2 | 392 | `rad0146_rsc63_table_direct` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/plugin/bands.cpp` | 1 | 2 | 440 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_plugin.h` | 1 | 2 | 164 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 2 | 239 | `rad0056_b16i8_kv` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 2 | 198 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe.hip` | 1 | 2 | 91 | `rad0115_moe_down_tiles` |
| `tests/build_test.cpp` | 1 | 2 | 100 | `rad0134_device_band_gate` |
| `arch/hyv4flash/hyv4flash.cpp` | 1 | 1 | 101 | `rad0155_expert_split` |
| `arch/hyv4flash/hyv4flash_common.h` | 1 | 1 | 37 | `rad0155_expert_split` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
| `core/device/aql.h` | 1 | 1 | 25 | `rad0152_rum79_queue_pick` |
| `core/diag/diag.h` | 1 | 1 | 20 | `rad0074_session_beyond_pool` |
| `core/diag/report.cpp` | 1 | 1 | 56 | `rad0074_session_beyond_pool` |
| `core/engine_diag.cpp` | 1 | 1 | 46 | `rad0074_session_beyond_pool` |
| `core/fleet/config.cpp` | 1 | 1 | 224 | `rad0142_draft_window_default` |
| `core/kvstream/bringup.cpp` | 1 | 1 | 64 | `rad0056_b16i8_kv` |
| `core/place/mover.cpp` | 1 | 1 | 66 | `rad0074_session_beyond_pool` |
| `core/plugin/testplugin/CMakeLists.txt` | 1 | 1 | 189 | `rad0048_abi44_kv_contract` |
| `core/plugin/testplugin/testplugin.cc` | 1 | 1 | 45 | `rad0048_abi44_kv_contract` |
| `core/runtime/kvbind.cpp` | 1 | 1 | 72 | `rad0056_b16i8_kv` |
| `core/runtime/xprefetch.h` | 1 | 1 | 122 | `rad0140_rsc61_xp_idle` |
| `core/sched/batch.cpp` | 1 | 1 | 113 | `rad0025_multiseq_pipelined_prefill` |
| `core/sched/geometry.cpp` | 1 | 1 | 164 | `rad0142_draft_window_default` |
| `core/sched/geometry.h` | 1 | 1 | 284 | `rad0142_draft_window_default` |
| `core/server/front.h` | 1 | 1 | 66 | `rad0078_sessions_fresh` |
| `docs/GUIDE.md` | 1 | 1 | 117 | `rad0081_tier_verify` |
| `libgeneric/gen_shapes.cpp` | 1 | 1 | 114 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d.h` | 1 | 1 | 37 | `rad0056_b16i8_kv` |
| `libr4d/r4d_attn_paged_h128_gqa4.hip` | 1 | 1 | 39 | `rad0056_b16i8_kv` |
| `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | 1 | 1 | 89 | `rad0107_gdn_update_no_spill` |
| `libr4d/r4d_plugin.h` | 1 | 1 | 82 | `rad0056_b16i8_kv` |
| `libr4d/r4d_shapes.cpp` | 1 | 1 | 28 | `rad0056_b16i8_kv` |
| `spec.md` | 1 | 1 | 109 | `rad0081_tier_verify` |
| `tests/fleet_config_test.cpp` | 1 | 1 | 165 | `rad0142_draft_window_default` |
| `tests/front_test.cpp` | 1 | 1 | 64 | `rad0078_sessions_fresh` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |
| `tests/ref_test.cpp` | 1 | 1 | 2 | `rad0153_rsc69_draft_vocab_spans` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 59 |
| `radiance-diag` | 61 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 60 |
| `radiance-vtp44-evidence` | 61 |
