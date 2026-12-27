# radiance patch footprint — 2.13.0

Upstream pin: `fdf733d9307ee462d1ac270973b7b7c18fde8609`.

64 composed patches; **1002 anchor edits** (990 upstream, 12 on patch-created files; 1008 expected match sites); 1028 total edits, 26 in created files; 129 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0056_b16i8_kv` | 29 | 6 | 99 | 99 | 105 | 10286 | 148813 |
| `rad0082_kv_cache_method` | 21 | 0 | 96 | 96 | 96 | 26442 | 49430 |
| `rad0126_nck06_nemochonk` | 10 | 0 | 56 | 56 | 56 | 3405 | 19253 |
| `rad0002_moe_remote_handoff` | 14 | 5 | 46 | 46 | 51 | 2654 | 61734 |
| `rad0044_expert_route_record_replay` | 16 | 0 | 38 | 38 | 38 | 3212 | 41229 |
| `rad0127_nck04_sparse_i8` | 6 | 0 | 38 | 38 | 38 | 2105 | 5882 |
| `rad0016_vtp14_rank_code_selection` | 10 | 5 | 34 | 34 | 39 | 5316 | 50690 |
| `rad0033_ts3_once` | 5 | 0 | 32 | 32 | 32 | 3567 | 12070 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 5165 | 15845 |
| `rad0080_tier_host_tokens` | 13 | 0 | 28 | 28 | 28 | 2744 | 14086 |
| `rad0081_tier_verify` | 13 | 0 | 27 | 27 | 27 | 13452 | 20016 |
| `rad0083_prefix_early_publish` | 14 | 0 | 27 | 27 | 27 | 3198 | 16770 |
| `rad0048_abi44_kv_contract` | 8 | 1 | 25 | 25 | 26 | 1296 | 8686 |
| `rad0036_prefill_governor` | 10 | 0 | 24 | 24 | 24 | 5927 | 28914 |
| `rad0140_rsc61_xp_idle` | 8 | 0 | 24 | 22 | 24 | 4799 | 18784 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3765 | 8726 |
| `rad0032_ts3_duplex` | 5 | 0 | 19 | 19 | 19 | 3326 | 14306 |
| `rad0143_rsc61_kv_on_step` | 7 | 0 | 16 | 16 | 16 | 1610 | 6957 |
| `rad0017_vtp14_n3_shared_rendezvous` | 6 | 4 | 15 | 15 | 19 | 1175 | 20712 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 0 | 14 | 14 | 14 | 3382 | 7565 |
| `rad0121_glm04_museglimmer_owned` | 2 | 0 | 14 | 14 | 14 | 2228 | 4635 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 593 | 3591 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 13 | 13 | 13 | 2689 | 10282 |
| `rad0130_context_defaults` | 3 | 0 | 13 | 10 | 13 | 874 | 6303 |
| `rad0018_vtp14_n2_tp_ownership` | 10 | 0 | 12 | 12 | 12 | 1069 | 13429 |
| `rad0128_glm10_pipelined_prefill` | 2 | 1 | 12 | 12 | 13 | 749 | 27850 |
| `rad0028_rank_consistent_block_drafts` | 3 | 0 | 11 | 11 | 11 | 1104 | 4703 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 8 | 0 | 11 | 11 | 11 | 828 | 4684 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0144_rsc53_experts_first` | 6 | 0 | 10 | 10 | 10 | 799 | 18368 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0102_native_device_weight_tables` | 3 | 0 | 10 | 10 | 10 | 457 | 4348 |
| `rad0132_tier_empty_leader` | 4 | 0 | 9 | 9 | 9 | 5459 | 5628 |
| `rad0120_glm03_kvfirst` | 3 | 0 | 9 | 9 | 9 | 1950 | 3453 |
| `rad0134_device_band_gate` | 5 | 0 | 9 | 9 | 9 | 612 | 7735 |
| `rad0074_session_beyond_pool` | 8 | 0 | 9 | 9 | 9 | 469 | 6605 |
| `rad0011_plan_memory` | 1 | 2 | 9 | 9 | 11 | 386 | 21561 |
| `rad0076_tier_kernels_per_rank` | 4 | 0 | 8 | 7 | 8 | 1128 | 2416 |
| `rad0138_stream_reload` | 1 | 0 | 8 | 8 | 8 | 601 | 4831 |
| `rad0125_nck05_ownership` | 1 | 0 | 8 | 8 | 8 | 553 | 1866 |
| `rad0142_draft_window_default` | 7 | 0 | 7 | 7 | 7 | 1787 | 5863 |
| `rad0098_explicit_rank_arch` | 1 | 0 | 7 | 7 | 7 | 812 | 1761 |
| `rad0106_moe_route_observer` | 1 | 0 | 7 | 1 | 7 | 637 | 2249 |
| `rad0079_tier_rebind_lost` | 6 | 0 | 7 | 7 | 7 | 467 | 1761 |
| `rad0021_vtp14_weighted_twoshot_3rank` | 3 | 0 | 6 | 6 | 6 | 1286 | 3892 |
| `rad0078_sessions_fresh` | 3 | 0 | 5 | 5 | 5 | 415 | 1875 |
| `rad0073_growth_error_status` | 3 | 0 | 5 | 5 | 5 | 364 | 5880 |
| `rad0101_qwen4_whole_expert_split` | 1 | 0 | 4 | 4 | 4 | 1040 | 2500 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0112_int8_kpar_launch` | 1 | 0 | 4 | 4 | 4 | 289 | 662 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0024_ts3_decode` | 1 | 0 | 3 | 3 | 3 | 702 | 1718 |
| `rad0136_prefill_loan_return` | 3 | 0 | 3 | 3 | 3 | 513 | 904 |
| `rad0137_helper_code_preload` | 1 | 0 | 3 | 3 | 3 | 267 | 1169 |
| `rad0146_rsc63_table_direct` | 1 | 0 | 2 | 2 | 2 | 392 | 1434 |
| `rad0030_int8_pipelined_prefill` | 1 | 0 | 2 | 2 | 2 | 248 | 222 |
| `rad0114_chain_beyond_upstream` | 1 | 0 | 2 | 2 | 2 | 114 | 146 |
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
| `core/engine_bringup.cpp` | 16 | 44 | 3864 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0029_rank_own_split`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0074_session_beyond_pool`, `rad0126_nck06_nemochonk`, `rad0130_context_defaults`, `rad0134_device_band_gate`, `rad0142_draft_window_default`, `rad0143_rsc61_kv_on_step`, `rad0144_rsc53_experts_first` |
| `core/config.cpp` | 13 | 18 | 1806 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0120_glm03_kvfirst`, `rad0130_context_defaults`, `rad0142_draft_window_default`, `rad0144_rsc53_experts_first` |
| `core/engine.cpp` | 11 | 36 | 5953 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record_replay`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0140_rsc61_xp_idle`, `rad0143_rsc61_kv_on_step` |
| `tests/config_test.cpp` | 10 | 13 | 2034 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0120_glm03_kvfirst`, `rad0144_rsc53_experts_first` |
| `core/rad_core.h` | 10 | 11 | 1118 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0130_context_defaults`, `rad0144_rsc53_experts_first` |
| `tests/mem_test.cpp` | 9 | 34 | 9019 | `rad0076_tier_kernels_per_rank`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step`, `rad0144_rsc53_experts_first` |
| `core/runtime/ctx.cpp` | 8 | 44 | 5528 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 8 | 32 | 4225 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv`, `rad0064_owned_weighted_head` |
| `arch/common/rad_arch.h` | 7 | 28 | 4244 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0056_b16i8_kv`, `rad0120_glm03_kvfirst`, `rad0121_glm04_museglimmer_owned`, `rad0125_nck05_ownership` |
| `tests/sched_test.cpp` | 7 | 9 | 615 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return`, `rad0142_draft_window_default` |
| `core/sched/scheduler.cpp` | 6 | 21 | 4097 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return` |
| `arch/common/rad_block_attn_gated_q.h` | 6 | 12 | 3498 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0056_b16i8_kv` |
| `kernelcommon/rad_ar_entry.h` | 5 | 30 | 4304 | `rad0017_vtp14_n3_shared_rendezvous`, `rad0021_vtp14_weighted_twoshot_3rank`, `rad0024_ts3_decode`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `arch/common/rad_block_moe_q.h` | 5 | 23 | 1899 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0044_expert_route_record_replay`, `rad0111_moe_route_report_opt_out`, `rad0126_nck06_nemochonk` |
| `core/runtime/ctx.h` | 5 | 15 | 885 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables`, `rad0140_rsc61_xp_idle` |
| `tests/sched_fakes.h` | 5 | 7 | 962 | `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0136_prefill_loan_return` |
| `core/engine_kv.cpp` | 5 | 5 | 1264 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step` |
| `core/runtime/tierexec.cpp` | 4 | 14 | 5630 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0132_tier_empty_leader`, `rad0143_rsc61_kv_on_step` |
| `arch/common/rad_block_gdn_q.h` | 4 | 12 | 4345 | `rad0018_vtp14_n2_tp_ownership`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `libr4d/r4d_rows.cpp` | 4 | 12 | 956 | `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0056_b16i8_kv`, `rad0127_nck04_sparse_i8` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 4 | 11 | 1679 | `rad0002_moe_remote_handoff`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0056_b16i8_kv`, `rad0101_qwen4_whole_expert_split` |
| `core/sched/scheduler.h` | 4 | 11 | 674 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/build/rad_builder.cpp` | 4 | 8 | 855 | `rad0016_vtp14_rank_code_selection`, `rad0056_b16i8_kv`, `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `core/server/dashboard.cpp` | 4 | 5 | 1237 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d.h` | 4 | 5 | 712 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0056_b16i8_kv` |
| `core/CMakeLists.txt` | 4 | 4 | 281 | `rad0036_prefill_governor`, `rad0055_step_phase_trace`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `core/engine_priv.h` | 4 | 4 | 237 | `rad0074_session_beyond_pool`, `rad0082_kv_cache_method`, `rad0140_rsc61_xp_idle`, `rad0143_rsc61_kv_on_step` |
| `core/server/bridges.h` | 4 | 4 | 1034 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/server/iface.h` | 4 | 4 | 1111 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `tests/CMakeLists.txt` | 4 | 4 | 152 | `rad0048_abi44_kv_contract`, `rad0056_b16i8_kv`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `arch/museglimmer/museglimmer.cpp` | 3 | 26 | 2195 | `rad0056_b16i8_kv`, `rad0121_glm04_museglimmer_owned`, `rad0128_glm10_pipelined_prefill` |
| `core/mem/prefix.cpp` | 3 | 25 | 9743 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_ar_twoshot_Nrank_exact.hip` | 3 | 23 | 3357 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `core/sched/mem_iface.h` | 3 | 14 | 6005 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/device/aql.cpp` | 3 | 13 | 982 | `rad0114_chain_beyond_upstream`, `rad0137_helper_code_preload`, `rad0138_stream_reload` |
| `core/mem/kvtier.h` | 3 | 13 | 3220 | `rad0079_tier_rebind_lost`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/mem/prefix.h` | 3 | 12 | 755 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/common/rad_block_dflash2.h` | 3 | 11 | 1348 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv` |
| `tests/arch_test.cpp` | 3 | 9 | 756 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv` |
| `core/runtime/issue.cpp` | 3 | 8 | 454 | `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `abi/rad_builder.h` | 3 | 7 | 467 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 256 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `core/runtime/tierexec.h` | 3 | 6 | 2387 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0143_rsc61_kv_on_step` |
| `arch/common/rad_block_mlp_q.h` | 3 | 5 | 750 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `core/sched/metrics_common.h` | 3 | 4 | 443 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0083_prefix_early_publish` |
| `tests/arch_fakes.h` | 3 | 3 | 201 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0106_moe_route_observer` |
| `arch/mistrallarge5/mistrallarge5.cpp` | 2 | 20 | 1053 | `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `arch/mistrallarge5/rad_block_sdsa.h` | 2 | 17 | 1126 | `rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8` |
| `core/fleet/fleet.cpp` | 2 | 15 | 1126 | `rad0070_managed_native_entry`, `rad0098_explicit_rank_arch` |
| `core/place/planner.cpp` | 2 | 6 | 447 | `rad0002_moe_remote_handoff`, `rad0134_device_band_gate` |
| `core/server/metrics.cpp` | 2 | 6 | 1923 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `tests/place_test.cpp` | 2 | 6 | 411 | `rad0134_device_band_gate`, `rad0140_rsc61_xp_idle` |
| `libr4d/r4d_gemm_i8a8.hip` | 2 | 5 | 371 | `rad0112_int8_kpar_launch`, `rad0116_kpar2_unchained_only` |
| `abi/rad_op_schemas.h` | 2 | 4 | 230 | `rad0044_expert_route_record_replay`, `rad0126_nck06_nemochonk` |
| `arch/common/rad_linear.h` | 2 | 3 | 394 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill` |
| `core/place/mover.h` | 2 | 3 | 192 | `rad0074_session_beyond_pool`, `rad0140_rsc61_xp_idle` |
| `core/server/metrics.h` | 2 | 3 | 963 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `abi/rad_runtime.h` | 2 | 2 | 127 | `rad0025_multiseq_pipelined_prefill`, `rad0044_expert_route_record_replay` |
| `core/engine_server.cpp` | 2 | 2 | 592 | `rad0002_moe_remote_handoff`, `rad0132_tier_empty_leader` |
| `core/mem/vram_budget.h` | 2 | 2 | 302 | `rad0029_rank_own_split`, `rad0144_rsc53_experts_first` |
| `libgeneric/gen_rows.cpp` | 2 | 2 | 127 | `rad0044_expert_route_record_replay`, `rad0119_qsa_score_row_libr3d` |
| `libr4d/r4d_args.h` | 2 | 2 | 96 | `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/museglimmer_test.cpp` | 2 | 2 | 34 | `rad0056_b16i8_kv`, `rad0128_glm10_pipelined_prefill` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 1 | 17 | 2315 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_latent_moe.h` | 1 | 16 | 699 | `rad0126_nck06_nemochonk` |
| `libr4d/r4d_attn_mqa_sparse_h256.hip` | 1 | 16 | 1039 | `rad0127_nck04_sparse_i8` |
| `core/mem/kvtier.cpp` | 1 | 14 | 2156 | `rad0082_kv_cache_method` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 1 | 11 | 856 | `rad0056_b16i8_kv` |
| `core/runtime/xprefetch.cpp` | 1 | 9 | 3302 | `rad0140_rsc61_xp_idle` |
| `core/plugin/select.cpp` | 1 | 8 | 1534 | `rad0016_vtp14_rank_code_selection` |
| `tests/abi_layout_table.h` | 1 | 8 | 347 | `rad0048_abi44_kv_contract` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 1 | 7 | 844 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_gdp.h` | 1 | 6 | 298 | `rad0126_nck06_nemochonk` |
| `core/plugin/loader.cpp` | 1 | 6 | 1031 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 6 | 1225 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_router.hip` | 1 | 5 | 436 | `rad0044_expert_route_record_replay` |
| `arch/common/rad_block_hc.h` | 1 | 4 | 166 | `rad0002_moe_remote_handoff` |
| `core/kvstream/stage.cpp` | 1 | 4 | 788 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 136 | `rad0070_managed_native_entry` |
| `kernelcommon/rad_gpu_shapes.h` | 1 | 4 | 164 | `rad0056_b16i8_kv` |
| `libref/ref_attn.cpp` | 1 | 4 | 518 | `rad0056_b16i8_kv` |
| `libref/ref_sdsa.cpp` | 1 | 4 | 137 | `rad0127_nck04_sparse_i8` |
| `tests/abi_layout_test.cpp` | 1 | 4 | 202 | `rad0048_abi44_kv_contract` |
| `core/mem/kv.cpp` | 1 | 3 | 407 | `rad0056_b16i8_kv` |
| `core/runtime/xp_state.h` | 1 | 3 | 630 | `rad0140_rsc61_xp_idle` |
| `core/server/front.cpp` | 1 | 3 | 285 | `rad0078_sessions_fresh` |
| `libr4d/r4d_model_bf16.hip` | 1 | 3 | 120 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe_mxfp4.hip` | 1 | 3 | 332 | `rad0126_nck06_nemochonk` |
| `core/diag/checks.cpp` | 1 | 2 | 149 | `rad0074_session_beyond_pool` |
| `core/engine.h` | 1 | 2 | 84 | `rad0002_moe_remote_handoff` |
| `core/engine_load.cpp` | 1 | 2 | 95 | `rad0002_moe_remote_handoff` |
| `core/format/table_copy.cpp` | 1 | 2 | 392 | `rad0146_rsc63_table_direct` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/place/planner.h` | 1 | 2 | 156 | `rad0134_device_band_gate` |
| `core/plugin/bands.cpp` | 1 | 2 | 423 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_plugin.h` | 1 | 2 | 164 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 2 | 239 | `rad0056_b16i8_kv` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 2 | 198 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe.hip` | 1 | 2 | 91 | `rad0115_moe_down_tiles` |
| `tests/build_test.cpp` | 1 | 2 | 100 | `rad0134_device_band_gate` |
| `arch/mistrallarge5/rad_block_ml5_mtp.h` | 1 | 1 | 151 | `rad0126_nck06_nemochonk` |
| `arch/qwen4exp_fp8/rad_block_mtp_hc.h` | 1 | 1 | 36 | `rad0002_moe_remote_handoff` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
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
| `libr4d/r4d_ar_entry.hip` | 1 | 1 | 28 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_ar_oneshot_2rank_exact.hip` | 1 | 1 | 243 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_attn_paged_h128_gqa4.hip` | 1 | 1 | 39 | `rad0056_b16i8_kv` |
| `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | 1 | 1 | 89 | `rad0107_gdn_update_no_spill` |
| `libr4d/r4d_plugin.h` | 1 | 1 | 82 | `rad0056_b16i8_kv` |
| `libr4d/r4d_shapes.cpp` | 1 | 1 | 28 | `rad0056_b16i8_kv` |
| `spec.md` | 1 | 1 | 759 | `rad0081_tier_verify` |
| `tests/fleet_config_test.cpp` | 1 | 1 | 165 | `rad0142_draft_window_default` |
| `tests/front_test.cpp` | 1 | 1 | 64 | `rad0078_sessions_fresh` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 59 |
| `radiance-diag` | 61 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 60 |
| `radiance-vtp44-evidence` | 61 |
