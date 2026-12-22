# radiance patch footprint — 2.11.0

Upstream pin: `127f164786e107d2c93c7021d9711db1c06a4a43`.

56 composed patches; **810 anchor edits** (797 upstream, 13 on patch-created files; 825 expected match sites); 836 total edits, 26 in created files; 108 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0082_kv_cache_method` | 21 | 0 | 79 | 79 | 79 | 51896 | 110944 |
| `rad0051_b16_kv_kernels` | 12 | 3 | 49 | 46 | 52 | 3950 | 113608 |
| `rad0002_moe_remote_handoff` | 14 | 5 | 46 | 46 | 51 | 2601 | 61537 |
| `rad0044_expert_route_record_replay` | 16 | 0 | 38 | 38 | 38 | 3212 | 41229 |
| `rad0083_prefix_early_publish` | 14 | 0 | 35 | 35 | 35 | 6311 | 30321 |
| `rad0052_b16_kv_geometries` | 11 | 0 | 34 | 31 | 34 | 2223 | 24389 |
| `rad0016_vtp14_rank_code_selection` | 10 | 5 | 33 | 33 | 38 | 5198 | 50508 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 5165 | 15845 |
| `rad0080_tier_host_tokens` | 13 | 0 | 28 | 28 | 28 | 2744 | 14086 |
| `rad0081_tier_verify` | 13 | 0 | 27 | 27 | 27 | 13593 | 19489 |
| `rad0036_prefill_governor` | 10 | 0 | 24 | 24 | 24 | 5927 | 28914 |
| `rad0048_abi44_kv_contract` | 8 | 1 | 23 | 23 | 24 | 1220 | 8575 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3765 | 8726 |
| `rad0032_ts3_duplex` | 5 | 0 | 19 | 19 | 19 | 3326 | 12195 |
| `rad0033_ts3_once` | 5 | 0 | 19 | 19 | 19 | 2533 | 6021 |
| `rad0050_b16_kv_runtime_contract` | 8 | 2 | 18 | 18 | 20 | 2889 | 15464 |
| `rad0121_glm04_museglimmer_owned` | 2 | 0 | 18 | 18 | 18 | 2732 | 4779 |
| `rad0113_aql_chain_upstream` | 2 | 0 | 17 | 17 | 17 | 19108 | 8420 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 15 | 15 | 15 | 2959 | 10906 |
| `rad0017_vtp14_n3_shared_rendezvous` | 6 | 4 | 15 | 15 | 19 | 1175 | 20712 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 0 | 14 | 14 | 14 | 3382 | 7565 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 593 | 3591 |
| `rad0049_qwen4exp_e4m3_kv` | 5 | 1 | 12 | 12 | 13 | 1258 | 10841 |
| `rad0018_vtp14_n2_tp_ownership` | 10 | 0 | 12 | 12 | 12 | 1069 | 13429 |
| `rad0128_glm10_pipelined_prefill` | 2 | 1 | 12 | 12 | 13 | 749 | 25741 |
| `rad0028_rank_consistent_block_drafts` | 3 | 0 | 11 | 11 | 11 | 1104 | 4703 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 7 | 0 | 10 | 10 | 10 | 715 | 4285 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0120_glm03_kvfirst` | 3 | 0 | 9 | 9 | 9 | 1950 | 3453 |
| `rad0102_native_device_weight_tables` | 3 | 0 | 9 | 9 | 9 | 437 | 2804 |
| `rad0011_plan_memory` | 1 | 2 | 9 | 9 | 11 | 386 | 19723 |
| `rad0122_muse_channel_parser` | 2 | 0 | 8 | 8 | 8 | 2719 | 42431 |
| `rad0117_mtp_grouped_norm` | 2 | 0 | 8 | 8 | 8 | 279 | 281 |
| `rad0098_explicit_rank_arch` | 1 | 0 | 7 | 7 | 7 | 812 | 1761 |
| `rad0106_moe_route_observer` | 1 | 0 | 7 | 1 | 7 | 637 | 2249 |
| `rad0079_tier_rebind_lost` | 6 | 0 | 7 | 7 | 7 | 467 | 1761 |
| `rad0021_vtp14_weighted_twoshot_3rank` | 3 | 0 | 6 | 6 | 6 | 1286 | 3892 |
| `rad0076_tier_kernels_per_rank` | 4 | 0 | 6 | 5 | 6 | 909 | 2227 |
| `rad0078_sessions_fresh` | 3 | 0 | 5 | 5 | 5 | 415 | 1875 |
| `rad0101_qwen4_whole_expert_split` | 1 | 0 | 4 | 4 | 4 | 1040 | 2505 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0114_chain_beyond_upstream` | 3 | 0 | 4 | 4 | 4 | 362 | 200 |
| `rad0112_int8_kpar_launch` | 1 | 0 | 4 | 4 | 4 | 289 | 662 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0024_ts3_decode` | 1 | 0 | 3 | 3 | 3 | 702 | 1718 |
| `rad0030_int8_pipelined_prefill` | 1 | 0 | 2 | 2 | 2 | 248 | 222 |
| `rad0115_moe_down_tiles` | 1 | 0 | 2 | 2 | 2 | 91 | 88 |
| `rad0111_moe_route_report_opt_out` | 1 | 0 | 2 | 2 | 2 | 86 | 341 |
| `rad0064_owned_weighted_head` | 1 | 0 | 1 | 1 | 1 | 591 | 878 |
| `rad0073_growth_error_status` | 1 | 0 | 1 | 1 | 1 | 107 | 691 |
| `rad0107_gdn_update_no_spill` | 1 | 0 | 1 | 1 | 1 | 89 | 513 |
| `rad0116_kpar2_unchained_only` | 1 | 0 | 1 | 1 | 1 | 82 | 87 |
| `rad0074_session_beyond_pool` | 1 | 0 | 1 | 1 | 1 | 77 | 1724 |
| `rad0043_expert_stats_protected` | 1 | 0 | 1 | 1 | 1 | 76 | 1910 |
| `rad0119_qsa_score_row_libr3d` | 1 | 0 | 1 | 1 | 1 | 51 | 68 |

## Upstream files (ranked by number of anchoring patches)

| Upstream file | Patches | Anchors | Anchor bytes | Patch IDs |
| --- | ---: | ---: | ---: | --- |
| `core/engine_bringup.cpp` | 10 | 27 | 2395 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0029_rank_own_split`, `rad0044_expert_route_record_replay`, `rad0050_b16_kv_runtime_contract`, `rad0074_session_beyond_pool` |
| `core/config.cpp` | 10 | 15 | 1095 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0050_b16_kv_runtime_contract`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0120_glm03_kvfirst` |
| `core/engine.cpp` | 9 | 31 | 5327 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record_replay`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `tests/config_test.cpp` | 9 | 11 | 1911 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0050_b16_kv_runtime_contract`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0120_glm03_kvfirst` |
| `core/runtime/ctx.cpp` | 8 | 44 | 5528 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 8 | 31 | 4261 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0052_b16_kv_geometries`, `rad0064_owned_weighted_head` |
| `core/rad_core.h` | 8 | 9 | 994 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `tests/arch_test.cpp` | 6 | 18 | 1155 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0117_mtp_grouped_norm` |
| `tests/mem_test.cpp` | 6 | 15 | 4430 | `rad0076_tier_kernels_per_rank`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/common/rad_block_attn_gated_q.h` | 6 | 12 | 3514 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0051_b16_kv_kernels` |
| `core/sched/scheduler.cpp` | 5 | 22 | 4402 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `kernelcommon/rad_ar_entry.h` | 5 | 19 | 3466 | `rad0017_vtp14_n3_shared_rendezvous`, `rad0021_vtp14_weighted_twoshot_3rank`, `rad0024_ts3_decode`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `arch/common/rad_arch.h` | 5 | 18 | 3504 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0120_glm03_kvfirst`, `rad0121_glm04_museglimmer_owned` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 5 | 15 | 1875 | `rad0002_moe_remote_handoff`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0101_qwen4_whole_expert_split` |
| `arch/common/rad_block_moe_q.h` | 4 | 19 | 1603 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0044_expert_route_record_replay`, `rad0111_moe_route_report_opt_out` |
| `core/runtime/ctx.h` | 4 | 14 | 818 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `arch/common/rad_block_gdn_q.h` | 4 | 12 | 4345 | `rad0018_vtp14_n2_tp_ownership`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `core/sched/scheduler.h` | 4 | 11 | 621 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/server/dashboard.cpp` | 4 | 5 | 1237 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `tests/sched_test.cpp` | 4 | 5 | 322 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/CMakeLists.txt` | 4 | 4 | 281 | `rad0036_prefill_governor`, `rad0055_step_phase_trace`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `core/server/bridges.h` | 4 | 4 | 1034 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/server/iface.h` | 4 | 4 | 1111 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d.h` | 4 | 4 | 614 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0052_b16_kv_geometries` |
| `tests/CMakeLists.txt` | 4 | 4 | 152 | `rad0048_abi44_kv_contract`, `rad0050_b16_kv_runtime_contract`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `arch/museglimmer/museglimmer.cpp` | 3 | 32 | 2836 | `rad0052_b16_kv_geometries`, `rad0121_glm04_museglimmer_owned`, `rad0128_glm10_pipelined_prefill` |
| `core/mem/prefix.cpp` | 3 | 24 | 19040 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_ar_twoshot_Nrank_exact.hip` | 3 | 22 | 3259 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 3 | 17 | 2052 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries` |
| `core/mem/prefix.h` | 3 | 14 | 6079 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/sched/mem_iface.h` | 3 | 14 | 6005 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/mem/kvtier.h` | 3 | 13 | 7627 | `rad0079_tier_rebind_lost`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d_gemm_i8a8.hip` | 3 | 13 | 8503 | `rad0112_int8_kpar_launch`, `rad0113_aql_chain_upstream`, `rad0116_kpar2_unchained_only` |
| `arch/common/rad_block_dflash2.h` | 3 | 11 | 1340 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts`, `rad0052_b16_kv_geometries` |
| `libr4d/r4d_rows.cpp` | 3 | 10 | 864 | `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0049_qwen4exp_e4m3_kv` |
| `abi/rad_builder.h` | 3 | 7 | 496 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `core/runtime/issue.cpp` | 3 | 7 | 434 | `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 247 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `arch/common/rad_block_mlp_q.h` | 3 | 5 | 750 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `core/sched/metrics_common.h` | 3 | 4 | 443 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0083_prefix_early_publish` |
| `tests/sched_fakes.h` | 3 | 4 | 791 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/engine_kv.cpp` | 3 | 3 | 624 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d_plugin.h` | 3 | 3 | 149 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries` |
| `tests/arch_fakes.h` | 3 | 3 | 201 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0106_moe_route_observer` |
| `core/fleet/fleet.cpp` | 2 | 15 | 1126 | `rad0070_managed_native_entry`, `rad0098_explicit_rank_arch` |
| `core/device/aql.cpp` | 2 | 11 | 11090 | `rad0113_aql_chain_upstream`, `rad0114_chain_beyond_upstream` |
| `core/runtime/tierexec.cpp` | 2 | 8 | 3402 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify` |
| `core/build/rad_builder.cpp` | 2 | 6 | 787 | `rad0016_vtp14_rank_code_selection`, `rad0050_b16_kv_runtime_contract` |
| `core/server/metrics.cpp` | 2 | 6 | 1923 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `arch/common/rad_linear.h` | 2 | 5 | 664 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill` |
| `core/runtime/tierexec.h` | 2 | 4 | 2273 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify` |
| `core/server/metrics.h` | 2 | 3 | 963 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `abi/rad_runtime.h` | 2 | 2 | 127 | `rad0025_multiseq_pipelined_prefill`, `rad0044_expert_route_record_replay` |
| `arch/qwen4exp_fp8/rad_block_mtp_hc.h` | 2 | 2 | 53 | `rad0002_moe_remote_handoff`, `rad0117_mtp_grouped_norm` |
| `libgeneric/gen_rows.cpp` | 2 | 2 | 127 | `rad0044_expert_route_record_replay`, `rad0119_qsa_score_row_libr3d` |
| `libr4d/r4d_args.h` | 2 | 2 | 96 | `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/museglimmer_test.cpp` | 2 | 2 | 34 | `rad0052_b16_kv_geometries`, `rad0128_glm10_pipelined_prefill` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 1 | 11 | 856 | `rad0051_b16_kv_kernels` |
| `core/mem/kvtier.cpp` | 1 | 10 | 12503 | `rad0082_kv_cache_method` |
| `core/plugin/select.cpp` | 1 | 8 | 1534 | `rad0016_vtp14_rank_code_selection` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 1 | 7 | 374 | `rad0052_b16_kv_geometries` |
| `core/plugin/loader.cpp` | 1 | 6 | 1031 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 6 | 1225 | `rad0016_vtp14_rank_code_selection` |
| `core/text/chatparse.cpp` | 1 | 6 | 2238 | `rad0122_muse_channel_parser` |
| `tests/abi_layout_table.h` | 1 | 6 | 251 | `rad0048_abi44_kv_contract` |
| `libgeneric/gen_router.hip` | 1 | 5 | 436 | `rad0044_expert_route_record_replay` |
| `arch/common/rad_block_hc.h` | 1 | 4 | 166 | `rad0002_moe_remote_handoff` |
| `core/kvstream/stage.cpp` | 1 | 4 | 788 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 136 | `rad0070_managed_native_entry` |
| `core/place/planner.cpp` | 1 | 4 | 267 | `rad0002_moe_remote_handoff` |
| `kernelcommon/rad_gpu_shapes.h` | 1 | 4 | 201 | `rad0051_b16_kv_kernels` |
| `libref/ref_attn.cpp` | 1 | 4 | 518 | `rad0051_b16_kv_kernels` |
| `tests/abi_layout_test.cpp` | 1 | 4 | 202 | `rad0048_abi44_kv_contract` |
| `core/mem/kv.cpp` | 1 | 3 | 407 | `rad0050_b16_kv_runtime_contract` |
| `core/server/front.cpp` | 1 | 3 | 285 | `rad0078_sessions_fresh` |
| `libr4d/r4d_model_bf16.hip` | 1 | 3 | 120 | `rad0051_b16_kv_kernels` |
| `abi/rad_op_schemas.h` | 1 | 2 | 84 | `rad0044_expert_route_record_replay` |
| `core/engine.h` | 1 | 2 | 84 | `rad0002_moe_remote_handoff` |
| `core/engine_load.cpp` | 1 | 2 | 95 | `rad0002_moe_remote_handoff` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/plugin/bands.cpp` | 1 | 2 | 423 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_plugin.h` | 1 | 2 | 164 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 2 | 239 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 2 | 198 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_moe.hip` | 1 | 2 | 91 | `rad0115_moe_down_tiles` |
| `tests/chatparse_test.cpp` | 1 | 2 | 481 | `rad0122_muse_channel_parser` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
| `core/engine_priv.h` | 1 | 1 | 118 | `rad0082_kv_cache_method` |
| `core/engine_server.cpp` | 1 | 1 | 124 | `rad0002_moe_remote_handoff` |
| `core/kvstream/bringup.cpp` | 1 | 1 | 64 | `rad0050_b16_kv_runtime_contract` |
| `core/mem/vram_budget.h` | 1 | 1 | 189 | `rad0029_rank_own_split` |
| `core/plugin/testplugin/CMakeLists.txt` | 1 | 1 | 189 | `rad0048_abi44_kv_contract` |
| `core/plugin/testplugin/testplugin.cc` | 1 | 1 | 45 | `rad0048_abi44_kv_contract` |
| `core/runtime/kvbind.cpp` | 1 | 1 | 72 | `rad0050_b16_kv_runtime_contract` |
| `core/sched/batch.cpp` | 1 | 1 | 113 | `rad0025_multiseq_pipelined_prefill` |
| `core/server/front.h` | 1 | 1 | 66 | `rad0078_sessions_fresh` |
| `docs/GUIDE.md` | 1 | 1 | 117 | `rad0081_tier_verify` |
| `libgeneric/gen_shapes.cpp` | 1 | 1 | 114 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d_ar_entry.hip` | 1 | 1 | 28 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_ar_oneshot_2rank_exact.hip` | 1 | 1 | 243 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_attn_paged_h128_gqa4.hip` | 1 | 1 | 39 | `rad0052_b16_kv_geometries` |
| `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | 1 | 1 | 89 | `rad0107_gdn_update_no_spill` |
| `libr4d/r4d_gemm_w2a8_nt.hip` | 1 | 1 | 160 | `rad0114_chain_beyond_upstream` |
| `libr4d/r4d_logits_gemm_i8.hip` | 1 | 1 | 88 | `rad0114_chain_beyond_upstream` |
| `libr4d/r4d_shapes.cpp` | 1 | 1 | 28 | `rad0051_b16_kv_kernels` |
| `spec.md` | 1 | 1 | 759 | `rad0081_tier_verify` |
| `tests/front_test.cpp` | 1 | 1 | 64 | `rad0078_sessions_fresh` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 51 |
| `radiance-diag` | 53 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 52 |
| `radiance-vtp44-evidence` | 53 |
