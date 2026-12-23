# radiance patch footprint — 2.12.0

Upstream pin: `45bdf760b6269c60f172a84ff5cad84107717569`.

54 composed patches; **849 anchor edits** (839 upstream, 10 on patch-created files; 855 expected match sites); 875 total edits, 26 in created files; 110 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0056_b16i8_kv` | 29 | 6 | 100 | 100 | 106 | 10346 | 148595 |
| `rad0082_kv_cache_method` | 21 | 0 | 85 | 85 | 85 | 54533 | 114825 |
| `rad0126_nck06_nemochonk` | 8 | 0 | 51 | 51 | 51 | 3038 | 15056 |
| `rad0002_moe_remote_handoff` | 14 | 5 | 46 | 46 | 51 | 2601 | 61537 |
| `rad0044_expert_route_record_replay` | 16 | 0 | 38 | 38 | 38 | 3212 | 41229 |
| `rad0083_prefix_early_publish` | 14 | 0 | 35 | 35 | 35 | 6311 | 30726 |
| `rad0016_vtp14_rank_code_selection` | 10 | 5 | 33 | 33 | 38 | 5198 | 50508 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 5165 | 15845 |
| `rad0080_tier_host_tokens` | 13 | 0 | 28 | 28 | 28 | 2744 | 14086 |
| `rad0081_tier_verify` | 13 | 0 | 27 | 27 | 27 | 13452 | 20016 |
| `rad0036_prefill_governor` | 10 | 0 | 24 | 24 | 24 | 5927 | 28914 |
| `rad0048_abi44_kv_contract` | 8 | 1 | 23 | 23 | 24 | 1220 | 8575 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3765 | 8726 |
| `rad0032_ts3_duplex` | 5 | 0 | 19 | 19 | 19 | 3326 | 12195 |
| `rad0033_ts3_once` | 5 | 0 | 19 | 19 | 19 | 2533 | 6021 |
| `rad0017_vtp14_n3_shared_rendezvous` | 6 | 4 | 15 | 15 | 19 | 1175 | 20712 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 0 | 14 | 14 | 14 | 3382 | 7565 |
| `rad0121_glm04_museglimmer_owned` | 2 | 0 | 14 | 14 | 14 | 2228 | 4635 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 593 | 3591 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 13 | 13 | 13 | 2689 | 10282 |
| `rad0130_context_defaults` | 3 | 0 | 13 | 10 | 13 | 874 | 4331 |
| `rad0018_vtp14_n2_tp_ownership` | 10 | 0 | 12 | 12 | 12 | 1069 | 13429 |
| `rad0128_glm10_pipelined_prefill` | 2 | 1 | 12 | 12 | 13 | 749 | 27850 |
| `rad0028_rank_consistent_block_drafts` | 3 | 0 | 11 | 11 | 11 | 1104 | 4703 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 7 | 0 | 10 | 10 | 10 | 715 | 4285 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0132_tier_empty_leader` | 4 | 0 | 9 | 9 | 9 | 5459 | 5628 |
| `rad0120_glm03_kvfirst` | 3 | 0 | 9 | 9 | 9 | 1950 | 3453 |
| `rad0102_native_device_weight_tables` | 3 | 0 | 9 | 9 | 9 | 437 | 2804 |
| `rad0011_plan_memory` | 1 | 2 | 9 | 9 | 11 | 386 | 19723 |
| `rad0076_tier_kernels_per_rank` | 4 | 0 | 8 | 7 | 8 | 1128 | 2416 |
| `rad0125_nck05_ownership` | 1 | 0 | 8 | 8 | 8 | 553 | 1866 |
| `rad0098_explicit_rank_arch` | 1 | 0 | 7 | 7 | 7 | 812 | 1761 |
| `rad0106_moe_route_observer` | 1 | 0 | 7 | 1 | 7 | 637 | 2249 |
| `rad0079_tier_rebind_lost` | 6 | 0 | 7 | 7 | 7 | 467 | 1761 |
| `rad0021_vtp14_weighted_twoshot_3rank` | 3 | 0 | 6 | 6 | 6 | 1286 | 3892 |
| `rad0078_sessions_fresh` | 3 | 0 | 5 | 5 | 5 | 415 | 1875 |
| `rad0073_growth_error_status` | 3 | 0 | 5 | 5 | 5 | 364 | 5880 |
| `rad0101_qwen4_whole_expert_split` | 1 | 0 | 4 | 4 | 4 | 1040 | 2505 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0112_int8_kpar_launch` | 1 | 0 | 4 | 4 | 4 | 289 | 662 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0024_ts3_decode` | 1 | 0 | 3 | 3 | 3 | 702 | 1718 |
| `rad0030_int8_pipelined_prefill` | 1 | 0 | 2 | 2 | 2 | 248 | 222 |
| `rad0114_chain_beyond_upstream` | 1 | 0 | 2 | 2 | 2 | 114 | 146 |
| `rad0115_moe_down_tiles` | 1 | 0 | 2 | 2 | 2 | 91 | 88 |
| `rad0111_moe_route_report_opt_out` | 1 | 0 | 2 | 2 | 2 | 86 | 341 |
| `rad0064_owned_weighted_head` | 1 | 0 | 1 | 1 | 1 | 591 | 878 |
| `rad0107_gdn_update_no_spill` | 1 | 0 | 1 | 1 | 1 | 89 | 513 |
| `rad0116_kpar2_unchained_only` | 1 | 0 | 1 | 1 | 1 | 82 | 87 |
| `rad0074_session_beyond_pool` | 1 | 0 | 1 | 1 | 1 | 77 | 1724 |
| `rad0043_expert_stats_protected` | 1 | 0 | 1 | 1 | 1 | 76 | 1910 |
| `rad0119_qsa_score_row_libr3d` | 1 | 0 | 1 | 1 | 1 | 51 | 68 |

## Upstream files (ranked by number of anchoring patches)

| Upstream file | Patches | Anchors | Anchor bytes | Patch IDs |
| --- | ---: | ---: | ---: | --- |
| `core/engine_bringup.cpp` | 12 | 36 | 3018 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0029_rank_own_split`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0074_session_beyond_pool`, `rad0126_nck06_nemochonk`, `rad0130_context_defaults` |
| `core/config.cpp` | 11 | 16 | 1097 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0120_glm03_kvfirst`, `rad0130_context_defaults` |
| `core/engine.cpp` | 9 | 31 | 5327 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record_replay`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `tests/config_test.cpp` | 9 | 11 | 1911 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0056_b16i8_kv`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0120_glm03_kvfirst` |
| `core/rad_core.h` | 9 | 10 | 1069 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0036_prefill_governor`, `rad0044_expert_route_record_replay`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0130_context_defaults` |
| `core/runtime/ctx.cpp` | 8 | 44 | 5528 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 8 | 32 | 4225 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv`, `rad0064_owned_weighted_head` |
| `arch/common/rad_arch.h` | 7 | 28 | 4244 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0056_b16i8_kv`, `rad0120_glm03_kvfirst`, `rad0121_glm04_museglimmer_owned`, `rad0125_nck05_ownership` |
| `tests/mem_test.cpp` | 7 | 28 | 8460 | `rad0076_tier_kernels_per_rank`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish`, `rad0132_tier_empty_leader` |
| `arch/common/rad_block_attn_gated_q.h` | 6 | 12 | 3498 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0056_b16i8_kv` |
| `core/sched/scheduler.cpp` | 5 | 22 | 4402 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `kernelcommon/rad_ar_entry.h` | 5 | 19 | 3466 | `rad0017_vtp14_n3_shared_rendezvous`, `rad0021_vtp14_weighted_twoshot_3rank`, `rad0024_ts3_decode`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/sched_test.cpp` | 5 | 7 | 443 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/common/rad_block_moe_q.h` | 4 | 19 | 1603 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0044_expert_route_record_replay`, `rad0111_moe_route_report_opt_out` |
| `core/runtime/ctx.h` | 4 | 14 | 818 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `arch/common/rad_block_gdn_q.h` | 4 | 12 | 4345 | `rad0018_vtp14_n2_tp_ownership`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `core/sched/scheduler.h` | 4 | 11 | 621 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `tests/sched_fakes.h` | 4 | 6 | 927 | `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/server/dashboard.cpp` | 4 | 5 | 1237 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/CMakeLists.txt` | 4 | 4 | 281 | `rad0036_prefill_governor`, `rad0055_step_phase_trace`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `core/engine_kv.cpp` | 4 | 4 | 1149 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0132_tier_empty_leader` |
| `core/server/bridges.h` | 4 | 4 | 1034 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/server/iface.h` | 4 | 4 | 1111 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d.h` | 4 | 4 | 614 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0056_b16i8_kv` |
| `tests/CMakeLists.txt` | 4 | 4 | 152 | `rad0048_abi44_kv_contract`, `rad0056_b16i8_kv`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `arch/museglimmer/museglimmer.cpp` | 3 | 28 | 2332 | `rad0056_b16i8_kv`, `rad0121_glm04_museglimmer_owned`, `rad0128_glm10_pipelined_prefill` |
| `core/mem/prefix.cpp` | 3 | 24 | 20158 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_ar_twoshot_Nrank_exact.hip` | 3 | 22 | 3259 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `core/mem/prefix.h` | 3 | 14 | 6386 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/sched/mem_iface.h` | 3 | 14 | 6005 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/mem/kvtier.h` | 3 | 13 | 7627 | `rad0079_tier_rebind_lost`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `arch/common/rad_block_dflash2.h` | 3 | 11 | 1348 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 3 | 10 | 1566 | `rad0002_moe_remote_handoff`, `rad0056_b16i8_kv`, `rad0101_qwen4_whole_expert_split` |
| `core/runtime/tierexec.cpp` | 3 | 10 | 5128 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0132_tier_empty_leader` |
| `libr4d/r4d_rows.cpp` | 3 | 10 | 864 | `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0056_b16i8_kv` |
| `tests/arch_test.cpp` | 3 | 8 | 679 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0056_b16i8_kv` |
| `abi/rad_builder.h` | 3 | 7 | 496 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `core/build/rad_builder.cpp` | 3 | 7 | 824 | `rad0016_vtp14_rank_code_selection`, `rad0056_b16i8_kv`, `rad0126_nck06_nemochonk` |
| `core/runtime/issue.cpp` | 3 | 7 | 434 | `rad0044_expert_route_record_replay`, `rad0055_step_phase_trace`, `rad0102_native_device_weight_tables` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 247 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `arch/common/rad_block_mlp_q.h` | 3 | 5 | 750 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `core/sched/metrics_common.h` | 3 | 4 | 443 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0083_prefix_early_publish` |
| `tests/arch_fakes.h` | 3 | 3 | 201 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record_replay`, `rad0106_moe_route_observer` |
| `core/fleet/fleet.cpp` | 2 | 15 | 1126 | `rad0070_managed_native_entry`, `rad0098_explicit_rank_arch` |
| `core/server/metrics.cpp` | 2 | 6 | 1923 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_gemm_i8a8.hip` | 2 | 5 | 371 | `rad0112_int8_kpar_launch`, `rad0116_kpar2_unchained_only` |
| `core/runtime/tierexec.h` | 2 | 4 | 2273 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify` |
| `arch/common/rad_linear.h` | 2 | 3 | 394 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill` |
| `core/server/metrics.h` | 2 | 3 | 963 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `abi/rad_runtime.h` | 2 | 2 | 127 | `rad0025_multiseq_pipelined_prefill`, `rad0044_expert_route_record_replay` |
| `core/engine_server.cpp` | 2 | 2 | 592 | `rad0002_moe_remote_handoff`, `rad0132_tier_empty_leader` |
| `libgeneric/gen_rows.cpp` | 2 | 2 | 127 | `rad0044_expert_route_record_replay`, `rad0119_qsa_score_row_libr3d` |
| `libr4d/r4d_args.h` | 2 | 2 | 96 | `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/museglimmer_test.cpp` | 2 | 2 | 34 | `rad0056_b16i8_kv`, `rad0128_glm10_pipelined_prefill` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 1 | 17 | 2315 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_latent_moe.h` | 1 | 16 | 699 | `rad0126_nck06_nemochonk` |
| `arch/mistrallarge5/mistrallarge5.cpp` | 1 | 13 | 765 | `rad0126_nck06_nemochonk` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 1 | 11 | 856 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_sdsa.h` | 1 | 10 | 683 | `rad0126_nck06_nemochonk` |
| `core/mem/kvtier.cpp` | 1 | 10 | 12503 | `rad0082_kv_cache_method` |
| `core/plugin/select.cpp` | 1 | 8 | 1534 | `rad0016_vtp14_rank_code_selection` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 1 | 7 | 844 | `rad0056_b16i8_kv` |
| `arch/mistrallarge5/rad_block_gdp.h` | 1 | 6 | 298 | `rad0126_nck06_nemochonk` |
| `core/plugin/loader.cpp` | 1 | 6 | 1031 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 6 | 1225 | `rad0016_vtp14_rank_code_selection` |
| `tests/abi_layout_table.h` | 1 | 6 | 251 | `rad0048_abi44_kv_contract` |
| `libgeneric/gen_router.hip` | 1 | 5 | 436 | `rad0044_expert_route_record_replay` |
| `arch/common/rad_block_hc.h` | 1 | 4 | 166 | `rad0002_moe_remote_handoff` |
| `core/kvstream/stage.cpp` | 1 | 4 | 788 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 136 | `rad0070_managed_native_entry` |
| `core/place/planner.cpp` | 1 | 4 | 267 | `rad0002_moe_remote_handoff` |
| `kernelcommon/rad_gpu_shapes.h` | 1 | 4 | 164 | `rad0056_b16i8_kv` |
| `libref/ref_attn.cpp` | 1 | 4 | 518 | `rad0056_b16i8_kv` |
| `tests/abi_layout_test.cpp` | 1 | 4 | 202 | `rad0048_abi44_kv_contract` |
| `core/mem/kv.cpp` | 1 | 3 | 407 | `rad0056_b16i8_kv` |
| `core/server/front.cpp` | 1 | 3 | 285 | `rad0078_sessions_fresh` |
| `libr4d/r4d_model_bf16.hip` | 1 | 3 | 120 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe_mxfp4.hip` | 1 | 3 | 332 | `rad0126_nck06_nemochonk` |
| `abi/rad_op_schemas.h` | 1 | 2 | 84 | `rad0044_expert_route_record_replay` |
| `core/device/aql.cpp` | 1 | 2 | 114 | `rad0114_chain_beyond_upstream` |
| `core/engine.h` | 1 | 2 | 84 | `rad0002_moe_remote_handoff` |
| `core/engine_load.cpp` | 1 | 2 | 95 | `rad0002_moe_remote_handoff` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/plugin/bands.cpp` | 1 | 2 | 423 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_plugin.h` | 1 | 2 | 164 | `rad0044_expert_route_record_replay` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 2 | 239 | `rad0056_b16i8_kv` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 2 | 198 | `rad0056_b16i8_kv` |
| `libr4d/r4d_moe.hip` | 1 | 2 | 91 | `rad0115_moe_down_tiles` |
| `arch/mistrallarge5/rad_block_ml5_mtp.h` | 1 | 1 | 151 | `rad0126_nck06_nemochonk` |
| `arch/qwen4exp_fp8/rad_block_mtp_hc.h` | 1 | 1 | 36 | `rad0002_moe_remote_handoff` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
| `core/engine_priv.h` | 1 | 1 | 118 | `rad0082_kv_cache_method` |
| `core/kvstream/bringup.cpp` | 1 | 1 | 64 | `rad0056_b16i8_kv` |
| `core/mem/vram_budget.h` | 1 | 1 | 189 | `rad0029_rank_own_split` |
| `core/plugin/testplugin/CMakeLists.txt` | 1 | 1 | 189 | `rad0048_abi44_kv_contract` |
| `core/plugin/testplugin/testplugin.cc` | 1 | 1 | 45 | `rad0048_abi44_kv_contract` |
| `core/runtime/kvbind.cpp` | 1 | 1 | 72 | `rad0056_b16i8_kv` |
| `core/sched/batch.cpp` | 1 | 1 | 113 | `rad0025_multiseq_pipelined_prefill` |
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
| `tests/front_test.cpp` | 1 | 1 | 64 | `rad0078_sessions_fresh` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 49 |
| `radiance-diag` | 51 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 50 |
| `radiance-vtp44-evidence` | 51 |
