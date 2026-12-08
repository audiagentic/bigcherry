# radiance patch footprint — 2.6.0

Upstream pin: `63965a4e2c146b131a54d2e28e8e4b3ab8fabc86`.

51 composed patches; **832 anchor edits** (800 upstream, 32 on patch-created files; 849 expected match sites); 861 total edits, 29 in created files; 102 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0082_kv_cache_method` | 21 | 0 | 77 | 77 | 77 | 45995 | 105972 |
| `rad0053_v4_kv_layouts` | 14 | 0 | 50 | 31 | 50 | 6380 | 28241 |
| `rad0051_b16_kv_kernels` | 12 | 3 | 47 | 44 | 50 | 3966 | 110002 |
| `rad0002_moe_remote_handoff` | 12 | 5 | 45 | 45 | 50 | 2552 | 60438 |
| `rad0083_prefix_early_publish` | 14 | 0 | 35 | 35 | 35 | 6002 | 30111 |
| `rad0045_expert_route_replay` | 16 | 0 | 35 | 35 | 35 | 2861 | 27418 |
| `rad0016_vtp14_rank_code_selection` | 10 | 5 | 34 | 34 | 39 | 4608 | 49717 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 5015 | 15736 |
| `rad0081_tier_verify` | 13 | 0 | 27 | 27 | 27 | 14253 | 20006 |
| `rad0080_tier_host_tokens` | 13 | 0 | 27 | 27 | 27 | 2674 | 9965 |
| `rad0052_b16_kv_geometries` | 9 | 0 | 26 | 23 | 26 | 1761 | 21351 |
| `rad0036_prefill_governor` | 10 | 0 | 24 | 24 | 24 | 5927 | 28914 |
| `rad0042_kv_b16_selftest` | 2 | 1 | 24 | 24 | 25 | 2957 | 11297 |
| `rad0054_attn_prefill_fp8` | 12 | 0 | 24 | 23 | 24 | 1569 | 16579 |
| `rad0048_abi44_kv_contract` | 8 | 1 | 24 | 24 | 25 | 1280 | 9426 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3792 | 8748 |
| `rad0032_ts3_duplex` | 5 | 0 | 18 | 16 | 18 | 3392 | 12132 |
| `rad0050_b16_kv_runtime_contract` | 8 | 2 | 18 | 18 | 20 | 2889 | 13401 |
| `rad0033_ts3_once` | 5 | 0 | 18 | 18 | 18 | 2552 | 6055 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 15 | 15 | 15 | 3839 | 11612 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 0 | 14 | 14 | 14 | 3382 | 7565 |
| `rad0044_expert_route_record` | 7 | 0 | 14 | 14 | 14 | 968 | 13697 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 571 | 3557 |
| `rad0049_qwen4exp_e4m3_kv` | 5 | 1 | 12 | 12 | 13 | 1258 | 10841 |
| `rad0018_vtp14_n2_tp_ownership` | 10 | 0 | 12 | 12 | 12 | 1098 | 13452 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 7 | 0 | 12 | 12 | 12 | 850 | 4411 |
| `rad0028_rank_consistent_block_drafts` | 3 | 0 | 11 | 11 | 11 | 1104 | 4703 |
| `rad0046_retained_moe_rows` | 7 | 1 | 11 | 11 | 12 | 604 | 4048 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0017_vtp14_n3_shared_rendezvous` | 5 | 5 | 10 | 10 | 15 | 991 | 53985 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0011_plan_memory` | 1 | 2 | 9 | 9 | 11 | 386 | 18764 |
| `rad0023_ar_timeline` | 1 | 0 | 7 | 7 | 7 | 2784 | 5434 |
| `rad0021_vtp14_weighted_twoshot_3rank` | 3 | 0 | 7 | 4 | 7 | 1396 | 4000 |
| `rad0079_tier_rebind_lost` | 6 | 0 | 7 | 7 | 7 | 467 | 1761 |
| `rad0031_ts_timeline` | 1 | 0 | 6 | 6 | 6 | 1982 | 5023 |
| `rad0030_int8_pipelined_prefill` | 3 | 0 | 6 | 6 | 6 | 959 | 1418 |
| `rad0076_tier_kernels_per_rank` | 4 | 0 | 6 | 5 | 6 | 911 | 2232 |
| `rad0098_explicit_rank_arch` | 1 | 0 | 6 | 6 | 6 | 688 | 1652 |
| `rad0078_sessions_fresh` | 3 | 0 | 5 | 5 | 5 | 415 | 1875 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0022_tune_pin` | 4 | 0 | 4 | 4 | 4 | 246 | 2197 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0024_ts3_decode` | 1 | 0 | 3 | 3 | 3 | 702 | 1718 |
| `rad0012_helper_kernel_config` | 2 | 1 | 3 | 3 | 4 | 95 | 1943 |
| `rad0064_owned_weighted_head` | 1 | 0 | 1 | 1 | 1 | 591 | 878 |
| `rad0008_hc_upmix_rt_sweep` | 1 | 0 | 1 | 1 | 1 | 360 | 1249 |
| `rad0100_dflash2_fold_kv_rows` | 1 | 0 | 1 | 1 | 1 | 336 | 656 |
| `rad0073_growth_error_status` | 1 | 0 | 1 | 1 | 1 | 107 | 691 |
| `rad0074_session_beyond_pool` | 1 | 0 | 1 | 1 | 1 | 77 | 1724 |
| `rad0043_expert_stats_protected` | 1 | 0 | 1 | 1 | 1 | 76 | 1910 |

## Upstream files (ranked by number of anchoring patches)

| Upstream file | Patches | Anchors | Anchor bytes | Patch IDs |
| --- | ---: | ---: | ---: | --- |
| `core/engine_bringup.cpp` | 17 | 37 | 3320 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0029_rank_own_split`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0074_session_beyond_pool`, `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/config.cpp` | 13 | 25 | 1873 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `tests/config_test.cpp` | 12 | 16 | 3516 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 11 | 40 | 5206 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0030_int8_pipelined_prefill`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0064_owned_weighted_head` |
| `core/rad_core.h` | 11 | 12 | 1167 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0054_attn_prefill_fp8`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/engine.cpp` | 10 | 32 | 5426 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/runtime/ctx.cpp` | 7 | 43 | 5571 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `tests/arch_test.cpp` | 7 | 16 | 1438 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `arch/common/rad_block_attn_gated_q.h` | 7 | 14 | 3816 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0051_b16_kv_kernels`, `rad0054_attn_prefill_fp8` |
| `libr4d/r4d_rows.cpp` | 6 | 17 | 1259 | `rad0012_helper_kernel_config`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0046_retained_moe_rows`, `rad0049_qwen4exp_e4m3_kv`, `rad0054_attn_prefill_fp8` |
| `arch/common/rad_block_dflash2.h` | 6 | 15 | 1823 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0100_dflash2_fold_kv_rows` |
| `tests/mem_test.cpp` | 6 | 14 | 4360 | `rad0076_tier_kernels_per_rank`, `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_plugin.h` | 6 | 6 | 282 | `rad0046_retained_moe_rows`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `core/sched/scheduler.cpp` | 5 | 22 | 4301 | `rad0036_prefill_governor`, `rad0073_growth_error_status`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 5 | 14 | 1051 | `rad0002_moe_remote_handoff`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts` |
| `kernelcommon/rad_ar_entry.h` | 5 | 11 | 2583 | `rad0017_vtp14_n3_shared_rendezvous`, `rad0021_vtp14_weighted_twoshot_3rank`, `rad0024_ts3_decode`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/CMakeLists.txt` | 5 | 5 | 154 | `rad0042_kv_b16_selftest`, `rad0048_abi44_kv_contract`, `rad0050_b16_kv_runtime_contract`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `libr4d/r4d_ar_twoshot_Nrank_exact.hip` | 4 | 26 | 5336 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0031_ts_timeline`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 4 | 18 | 2143 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts` |
| `core/runtime/ctx.h` | 4 | 16 | 1036 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `arch/common/rad_block_gdn_q.h` | 4 | 12 | 4345 | `rad0018_vtp14_n2_tp_ownership`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `core/sched/scheduler.h` | 4 | 11 | 621 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/common/rad_arch.h` | 4 | 8 | 1585 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0054_attn_prefill_fp8` |
| `core/server/dashboard.cpp` | 4 | 5 | 1237 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `tests/sched_test.cpp` | 4 | 5 | 322 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/CMakeLists.txt` | 4 | 4 | 281 | `rad0036_prefill_governor`, `rad0055_step_phase_trace`, `rad0070_managed_native_entry`, `rad0082_kv_cache_method` |
| `core/server/adapters.h` | 4 | 4 | 1034 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `core/server/iface.h` | 4 | 4 | 1111 | `rad0079_tier_rebind_lost`, `rad0080_tier_host_tokens`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d.h` | 4 | 4 | 614 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0052_b16_kv_geometries` |
| `core/mem/prefix.cpp` | 3 | 23 | 16453 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `arch/common/rad_block_moe_q.h` | 3 | 17 | 1386 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0045_expert_route_replay` |
| `core/mem/prefix.h` | 3 | 14 | 5457 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/sched/mem_iface.h` | 3 | 14 | 6073 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `core/mem/kvtier.h` | 3 | 13 | 7627 | `rad0079_tier_rebind_lost`, `rad0081_tier_verify`, `rad0082_kv_cache_method` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 3 | 10 | 528 | `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `abi/rad_builder.h` | 3 | 7 | 503 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `core/build/rad_builder.cpp` | 3 | 7 | 798 | `rad0016_vtp14_rank_code_selection`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 255 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `arch/common/rad_linear.h` | 3 | 6 | 822 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0030_int8_pipelined_prefill` |
| `arch/common/rad_block_mlp_q.h` | 3 | 5 | 750 | `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `core/sched/metrics_common.h` | 3 | 4 | 443 | `rad0036_prefill_governor`, `rad0080_tier_host_tokens`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_args.h` | 3 | 4 | 165 | `rad0012_helper_kernel_config`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `tests/sched_fakes.h` | 3 | 4 | 791 | `rad0080_tier_host_tokens`, `rad0082_kv_cache_method`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 2 | 17 | 1060 | `rad0051_b16_kv_kernels`, `rad0053_v4_kv_layouts` |
| `core/fleet/fleet.cpp` | 2 | 14 | 1002 | `rad0070_managed_native_entry`, `rad0098_explicit_rank_arch` |
| `core/runtime/tierexec.cpp` | 2 | 8 | 4062 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify` |
| `core/server/metrics.cpp` | 2 | 6 | 1923 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `libr4d/r4d_model_bf16.hip` | 2 | 5 | 224 | `rad0051_b16_kv_kernels`, `rad0053_v4_kv_layouts` |
| `core/mem/kv.cpp` | 2 | 4 | 418 | `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts` |
| `core/runtime/tierexec.h` | 2 | 4 | 2273 | `rad0076_tier_kernels_per_rank`, `rad0081_tier_verify` |
| `core/server/metrics.h` | 2 | 3 | 963 | `rad0036_prefill_governor`, `rad0083_prefix_early_publish` |
| `abi/rad_runtime.h` | 2 | 2 | 154 | `rad0025_multiseq_pipelined_prefill`, `rad0045_expert_route_replay` |
| `core/runtime/issue.cpp` | 2 | 2 | 167 | `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `libr4d/r4d_shapes.cpp` | 2 | 2 | 61 | `rad0046_retained_moe_rows`, `rad0051_b16_kv_kernels` |
| `tests/arch_fakes.h` | 2 | 2 | 112 | `rad0002_moe_remote_handoff`, `rad0045_expert_route_replay` |
| `libr4d/r4d_selftest.cpp` | 1 | 23 | 2955 | `rad0042_kv_b16_selftest` |
| `core/mem/kvtier.cpp` | 1 | 10 | 9565 | `rad0082_kv_cache_method` |
| `core/plugin/select.cpp` | 1 | 8 | 1534 | `rad0016_vtp14_rank_code_selection` |
| `tests/abi_layout_table.h` | 1 | 8 | 347 | `rad0048_abi44_kv_contract` |
| `libr4d/r4d_ar_oneshot_Nrank_exact.hip` | 1 | 7 | 2784 | `rad0023_ar_timeline` |
| `core/plugin/loader.cpp` | 1 | 6 | 534 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 6 | 1154 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_router.hip` | 1 | 5 | 436 | `rad0045_expert_route_replay` |
| `arch/common/rad_block_hc.h` | 1 | 4 | 166 | `rad0002_moe_remote_handoff` |
| `core/kvstream/stage.cpp` | 1 | 4 | 638 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 114 | `rad0070_managed_native_entry` |
| `core/place/planner.cpp` | 1 | 4 | 267 | `rad0002_moe_remote_handoff` |
| `kernelcommon/rad_gpu_shapes.h` | 1 | 4 | 201 | `rad0051_b16_kv_kernels` |
| `libref/ref_attn.cpp` | 1 | 4 | 518 | `rad0051_b16_kv_kernels` |
| `core/server/front.cpp` | 1 | 3 | 285 | `rad0078_sessions_fresh` |
| `libr4d/r4d_moe.hip` | 1 | 3 | 225 | `rad0046_retained_moe_rows` |
| `tests/abi_layout_test.cpp` | 1 | 3 | 151 | `rad0048_abi44_kv_contract` |
| `abi/rad_op_schemas.h` | 1 | 2 | 84 | `rad0045_expert_route_replay` |
| `core/engine.h` | 1 | 2 | 84 | `rad0002_moe_remote_handoff` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/plugin/bands.cpp` | 1 | 2 | 423 | `rad0016_vtp14_rank_code_selection` |
| `libgeneric/gen_plugin.h` | 1 | 2 | 164 | `rad0045_expert_route_replay` |
| `arch/common/rad_block_mtp_hc.h` | 1 | 1 | 36 | `rad0002_moe_remote_handoff` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
| `core/engine_priv.h` | 1 | 1 | 118 | `rad0082_kv_cache_method` |
| `core/kvstream/bringup.cpp` | 1 | 1 | 64 | `rad0050_b16_kv_runtime_contract` |
| `core/mem/vram_budget.h` | 1 | 1 | 189 | `rad0029_rank_own_split` |
| `core/plugin/testplugin/CMakeLists.txt` | 1 | 1 | 189 | `rad0048_abi44_kv_contract` |
| `core/plugin/testplugin/testplugin.cc` | 1 | 1 | 45 | `rad0048_abi44_kv_contract` |
| `core/runtime/kvbind.cpp` | 1 | 1 | 72 | `rad0050_b16_kv_runtime_contract` |
| `core/sched/batch.cpp` | 1 | 1 | 113 | `rad0025_multiseq_pipelined_prefill` |
| `core/server/front.h` | 1 | 1 | 66 | `rad0078_sessions_fresh` |
| `docs/GUIDE.md` | 1 | 1 | 117 | `rad0081_tier_verify` |
| `libgeneric/gen_rows.cpp` | 1 | 1 | 76 | `rad0045_expert_route_replay` |
| `libgeneric/gen_shapes.cpp` | 1 | 1 | 114 | `rad0045_expert_route_replay` |
| `libr4d/r4d_ar_entry.hip` | 1 | 1 | 28 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_ar_oneshot_2rank_exact.hip` | 1 | 1 | 303 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 1 | 250 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_attn_paged_h128_gqa4.hip` | 1 | 1 | 39 | `rad0052_b16_kv_geometries` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 1 | 203 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_fp8_layout.cpp` | 1 | 1 | 55 | `rad0046_retained_moe_rows` |
| `libr4d/r4d_hc_bf16.hip` | 1 | 1 | 360 | `rad0008_hc_upmix_rt_sweep` |
| `libr4d/r4d_layout.cpp` | 1 | 1 | 51 | `rad0046_retained_moe_rows` |
| `libr4d/r4d_quant_act_fp8.hip` | 1 | 1 | 42 | `rad0046_retained_moe_rows` |
| `spec.md` | 1 | 1 | 759 | `rad0081_tier_verify` |
| `tests/front_test.cpp` | 1 | 1 | 64 | `rad0078_sessions_fresh` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 43 |
| `radiance-diag` | 46 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 44 |
| `radiance-vtp44-evidence` | 47 |
