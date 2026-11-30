# radiance patch footprint — 2.4.1

Upstream pin: `fe12b49a610b6b7f57f747a84369441a258fabe3`.

42 composed patches; **660 anchor edits** (625 upstream, 35 on patch-created files; 682 expected match sites); 690 total edits, 30 in created files; 84 upstream files.

Counts are lexical, not a measure of independent semantics, net code savings, or successful application. Regex anchor bytes and full replacement text bytes are counted as authored, not as actual upstream match or net diff bytes.

## Patches (ranked by non-create anchor edits)

| Patch | Upstream files | Created files | Anchors | Upstream anchors | Edits | Anchor bytes | Inserted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rad0053_v4_kv_layouts` | 13 | 0 | 58 | 35 | 58 | 6281 | 28064 |
| `rad0051_b16_kv_kernels` | 11 | 3 | 45 | 42 | 48 | 3944 | 96807 |
| `rad0002_moe_remote_handoff` | 10 | 5 | 40 | 40 | 45 | 2279 | 52854 |
| `rad0016_vtp14_rank_code_selection` | 11 | 5 | 38 | 38 | 43 | 5760 | 52292 |
| `rad0045_expert_route_replay` | 15 | 0 | 36 | 36 | 36 | 3102 | 27790 |
| `rad0055_step_phase_trace` | 5 | 0 | 30 | 30 | 30 | 4777 | 15278 |
| `rad0036_prefill_governor` | 11 | 1 | 29 | 29 | 30 | 8060 | 38014 |
| `rad0048_abi44_kv_contract` | 9 | 1 | 28 | 28 | 29 | 1805 | 9303 |
| `rad0054_attn_prefill_fp8` | 11 | 0 | 25 | 24 | 25 | 1500 | 16621 |
| `rad0049_qwen4exp_e4m3_kv` | 7 | 1 | 23 | 23 | 24 | 2166 | 16136 |
| `rad0052_b16_kv_geometries` | 8 | 0 | 23 | 20 | 23 | 1824 | 21134 |
| `rad0025_multiseq_pipelined_prefill` | 7 | 0 | 21 | 21 | 21 | 3792 | 8748 |
| `rad0042_kv_b16_selftest` | 2 | 1 | 21 | 21 | 22 | 3094 | 11061 |
| `rad0032_ts3_duplex` | 5 | 0 | 18 | 16 | 18 | 3361 | 12065 |
| `rad0033_ts3_once` | 5 | 0 | 18 | 18 | 18 | 2540 | 6038 |
| `rad0050_b16_kv_runtime_contract` | 8 | 2 | 17 | 17 | 19 | 3454 | 13568 |
| `rad0018_vtp14_n2_tp_ownership` | 11 | 0 | 17 | 17 | 17 | 1520 | 14520 |
| `rad0044_expert_route_record` | 7 | 0 | 16 | 16 | 16 | 1285 | 13897 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | 6 | 0 | 15 | 15 | 15 | 3555 | 11204 |
| `rad0070_managed_native_entry` | 4 | 0 | 14 | 14 | 14 | 571 | 3557 |
| `rad0020_vtp14_tp3_pipelined_prefill` | 7 | 0 | 13 | 13 | 13 | 1003 | 4490 |
| `rad0027_mixed_one_pipelined_prefill` | 4 | 0 | 12 | 12 | 12 | 3219 | 5580 |
| `rad0046_retained_moe_rows` | 7 | 1 | 12 | 12 | 13 | 605 | 4271 |
| `rad0026_mixed_pipelined_prefill` | 4 | 0 | 10 | 10 | 10 | 2638 | 7332 |
| `rad0010_routing_evidence` | 2 | 1 | 10 | 10 | 11 | 488 | 14328 |
| `rad0023_ar_timeline` | 1 | 0 | 7 | 7 | 7 | 1677 | 4552 |
| `rad0017_vtp14_n3_shared_rendezvous` | 4 | 5 | 7 | 7 | 12 | 909 | 49227 |
| `rad0028_rank_consistent_block_drafts` | 3 | 0 | 7 | 7 | 7 | 694 | 2570 |
| `rad0011_plan_memory` | 1 | 2 | 7 | 7 | 9 | 300 | 16507 |
| `rad0031_ts_timeline` | 1 | 0 | 6 | 6 | 6 | 1982 | 5023 |
| `rad0021_vtp14_weighted_twoshot_3rank` | 3 | 0 | 6 | 3 | 6 | 1703 | 3253 |
| `rad0030_int8_pipelined_prefill` | 3 | 0 | 6 | 6 | 6 | 959 | 1418 |
| `rad0022_tune_pin` | 4 | 0 | 6 | 6 | 6 | 544 | 2446 |
| `rad0029_rank_own_split` | 3 | 0 | 4 | 4 | 4 | 691 | 4350 |
| `rad0004_moe_remote_diagnostics` | 1 | 1 | 4 | 4 | 5 | 222 | 5779 |
| `rad0024_ts3_decode` | 1 | 0 | 3 | 3 | 3 | 684 | 1670 |
| `rad0012_helper_kernel_config` | 2 | 1 | 3 | 3 | 4 | 95 | 1943 |
| `rad0064_owned_weighted_head` | 1 | 0 | 1 | 1 | 1 | 591 | 878 |
| `rad0008_hc_upmix_rt_sweep` | 1 | 0 | 1 | 1 | 1 | 360 | 1249 |
| `rad0073_growth_error_status` | 1 | 0 | 1 | 1 | 1 | 107 | 691 |
| `rad0074_session_beyond_pool` | 1 | 0 | 1 | 1 | 1 | 77 | 1724 |
| `rad0043_expert_stats_protected` | 1 | 0 | 1 | 1 | 1 | 76 | 1910 |

## Upstream files (ranked by number of anchoring patches)

| Upstream file | Patches | Anchors | Anchor bytes | Patch IDs |
| --- | ---: | ---: | ---: | --- |
| `core/engine_bringup.cpp` | 14 | 33 | 2653 | `rad0002_moe_remote_handoff`, `rad0011_plan_memory`, `rad0016_vtp14_rank_code_selection`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0029_rank_own_split`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0074_session_beyond_pool` |
| `arch/qwen35_fp8/qwen35_fp8.cpp` | 11 | 43 | 5595 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0030_int8_pipelined_prefill`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8`, `rad0064_owned_weighted_head` |
| `core/config.cpp` | 10 | 34 | 4638 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `tests/config_test.cpp` | 10 | 13 | 1907 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `core/rad_core.h` | 8 | 9 | 545 | `rad0016_vtp14_rank_code_selection`, `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0022_tune_pin`, `rad0036_prefill_governor`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0054_attn_prefill_fp8` |
| `core/runtime/ctx.cpp` | 7 | 43 | 5333 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `libr4d/r4d_rows.cpp` | 7 | 21 | 1429 | `rad0012_helper_kernel_config`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0045_expert_route_replay`, `rad0046_retained_moe_rows`, `rad0049_qwen4exp_e4m3_kv`, `rad0054_attn_prefill_fp8` |
| `tests/arch_test.cpp` | 7 | 12 | 1094 | `rad0027_mixed_one_pipelined_prefill`, `rad0028_rank_consistent_block_drafts`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `libr4d/r4d_plugin.h` | 7 | 8 | 459 | `rad0045_expert_route_replay`, `rad0046_retained_moe_rows`, `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `core/engine.cpp` | 6 | 21 | 1287 | `rad0002_moe_remote_handoff`, `rad0010_routing_evidence`, `rad0017_vtp14_n3_shared_rendezvous`, `rad0043_expert_stats_protected`, `rad0044_expert_route_record`, `rad0045_expert_route_replay` |
| `arch/common/rad_block_attn_gated_q.h` | 6 | 13 | 3725 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill`, `rad0051_b16_kv_kernels`, `rad0054_attn_prefill_fp8` |
| `libr4d/r4d_ar_entry.hip` | 5 | 8 | 2775 | `rad0017_vtp14_n3_shared_rendezvous`, `rad0021_vtp14_weighted_twoshot_3rank`, `rad0024_ts3_decode`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `libr4d/r4d_ar_twoshot_Nrank_exact.hip` | 4 | 26 | 5336 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0031_ts_timeline`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `libr4d/r4d_attn_paged_gqa8.hip` | 4 | 18 | 2143 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts` |
| `core/runtime/ctx.h` | 4 | 16 | 1036 | `rad0002_moe_remote_handoff`, `rad0044_expert_route_record`, `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | 4 | 13 | 1006 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts` |
| `arch/common/rad_arch.h` | 4 | 9 | 1618 | `rad0002_moe_remote_handoff`, `rad0018_vtp14_n2_tp_ownership`, `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0054_attn_prefill_fp8` |
| `libr4d/r4d.h` | 4 | 4 | 614 | `rad0021_vtp14_weighted_twoshot_3rank`, `rad0032_ts3_duplex`, `rad0033_ts3_once`, `rad0052_b16_kv_geometries` |
| `tests/CMakeLists.txt` | 4 | 4 | 105 | `rad0042_kv_b16_selftest`, `rad0048_abi44_kv_contract`, `rad0050_b16_kv_runtime_contract`, `rad0070_managed_native_entry` |
| `libr4d/r4d_qk_norm_rope_gate.hip` | 3 | 22 | 1683 | `rad0049_qwen4exp_e4m3_kv`, `rad0051_b16_kv_kernels`, `rad0053_v4_kv_layouts` |
| `arch/common/rad_block_moe_q.h` | 3 | 16 | 1336 | `rad0002_moe_remote_handoff`, `rad0004_moe_remote_diagnostics`, `rad0045_expert_route_replay` |
| `arch/common/rad_block_gdn_q.h` | 3 | 11 | 4245 | `rad0025_multiseq_pipelined_prefill`, `rad0026_mixed_pipelined_prefill`, `rad0027_mixed_one_pipelined_prefill` |
| `libr4d/r4d_attn_paged_h256_gqa6.hip` | 3 | 10 | 471 | `rad0052_b16_kv_geometries`, `rad0053_v4_kv_layouts`, `rad0054_attn_prefill_fp8` |
| `core/build/rad_builder.cpp` | 3 | 9 | 1137 | `rad0016_vtp14_rank_code_selection`, `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts` |
| `abi/rad_builder.h` | 3 | 7 | 673 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `abi/rad_abi_layout_rows.h` | 3 | 6 | 255 | `rad0018_vtp14_n2_tp_ownership`, `rad0020_vtp14_tp3_pipelined_prefill`, `rad0048_abi44_kv_contract` |
| `arch/common/rad_linear.h` | 3 | 6 | 811 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0025_multiseq_pipelined_prefill`, `rad0030_int8_pipelined_prefill` |
| `libr4d/r4d_shapes.cpp` | 3 | 6 | 287 | `rad0045_expert_route_replay`, `rad0046_retained_moe_rows`, `rad0051_b16_kv_kernels` |
| `libr4d/r4d_args.h` | 3 | 4 | 165 | `rad0012_helper_kernel_config`, `rad0032_ts3_duplex`, `rad0033_ts3_once` |
| `libr4d/r4d_selftest.cpp` | 2 | 24 | 3433 | `rad0042_kv_b16_selftest`, `rad0049_qwen4exp_e4m3_kv` |
| `core/sched/scheduler.cpp` | 2 | 8 | 2594 | `rad0036_prefill_governor`, `rad0073_growth_error_status` |
| `libr4d/r4d_moe.hip` | 2 | 7 | 535 | `rad0045_expert_route_replay`, `rad0046_retained_moe_rows` |
| `arch/common/rad_block_dflash2.h` | 2 | 6 | 682 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0028_rank_consistent_block_drafts` |
| `core/mem/kv.cpp` | 2 | 6 | 477 | `rad0050_b16_kv_runtime_contract`, `rad0053_v4_kv_layouts` |
| `libr4d/r4d_model_bf16.hip` | 2 | 5 | 212 | `rad0051_b16_kv_kernels`, `rad0053_v4_kv_layouts` |
| `arch/common/rad_block_mlp_q.h` | 2 | 4 | 618 | `rad0019_vtp14_n2_tp_ownership_fp8`, `rad0030_int8_pipelined_prefill` |
| `abi/rad_runtime.h` | 2 | 2 | 154 | `rad0025_multiseq_pipelined_prefill`, `rad0045_expert_route_replay` |
| `core/CMakeLists.txt` | 2 | 2 | 170 | `rad0055_step_phase_trace`, `rad0070_managed_native_entry` |
| `core/runtime/issue.cpp` | 2 | 2 | 167 | `rad0045_expert_route_replay`, `rad0055_step_phase_trace` |
| `tests/arch_fakes.h` | 2 | 2 | 112 | `rad0002_moe_remote_handoff`, `rad0045_expert_route_replay` |
| `tests/abi_layout_table.h` | 1 | 9 | 375 | `rad0048_abi44_kv_contract` |
| `core/fleet/fleet.cpp` | 1 | 8 | 314 | `rad0070_managed_native_entry` |
| `core/plugin/select.cpp` | 1 | 8 | 1516 | `rad0016_vtp14_rank_code_selection` |
| `libr4d/r4d_ar_oneshot_Nrank_exact.hip` | 1 | 7 | 1677 | `rad0023_ar_timeline` |
| `core/device/aql.cpp` | 1 | 5 | 775 | `rad0016_vtp14_rank_code_selection` |
| `core/plugin/registry.h` | 1 | 5 | 1094 | `rad0016_vtp14_rank_code_selection` |
| `tests/abi_layout_test.cpp` | 1 | 5 | 361 | `rad0048_abi44_kv_contract` |
| `core/kvstream/stage.cpp` | 1 | 4 | 638 | `rad0055_step_phase_trace` |
| `core/main.cpp` | 1 | 4 | 114 | `rad0070_managed_native_entry` |
| `core/place/planner.cpp` | 1 | 4 | 267 | `rad0002_moe_remote_handoff` |
| `core/server/metrics.cpp` | 1 | 4 | 1607 | `rad0036_prefill_governor` |
| `libref/ref_attn.cpp` | 1 | 4 | 518 | `rad0051_b16_kv_kernels` |
| `arch/qwen35_bf16/qwen35_bf16.cpp` | 1 | 3 | 447 | `rad0018_vtp14_n2_tp_ownership` |
| `core/plugin/loader.cpp` | 1 | 3 | 600 | `rad0016_vtp14_rank_code_selection` |
| `arch/common/rad_block_hc.h` | 1 | 2 | 99 | `rad0002_moe_remote_handoff` |
| `core/engine.h` | 1 | 2 | 84 | `rad0002_moe_remote_handoff` |
| `core/mem/vram_budget.cpp` | 1 | 2 | 226 | `rad0029_rank_own_split` |
| `core/plugin/bands.cpp` | 1 | 2 | 423 | `rad0016_vtp14_rank_code_selection` |
| `core/sched/metrics.h` | 1 | 2 | 724 | `rad0036_prefill_governor` |
| `core/sched/scheduler.h` | 1 | 2 | 233 | `rad0036_prefill_governor` |
| `core/server/adapters.h` | 1 | 2 | 595 | `rad0036_prefill_governor` |
| `core/server/iface.h` | 1 | 2 | 826 | `rad0036_prefill_governor` |
| `core/server/metrics.h` | 1 | 2 | 860 | `rad0036_prefill_governor` |
| `abi/rad_abi.h` | 1 | 1 | 32 | `rad0048_abi44_kv_contract` |
| `arch/common/rad_block_attn_gated.h` | 1 | 1 | 25 | `rad0018_vtp14_n2_tp_ownership` |
| `arch/common/rad_block_gdn.h` | 1 | 1 | 27 | `rad0018_vtp14_n2_tp_ownership` |
| `arch/common/rad_block_mlp.h` | 1 | 1 | 33 | `rad0018_vtp14_n2_tp_ownership` |
| `core/build/rad_build.h` | 1 | 1 | 50 | `rad0016_vtp14_rank_code_selection` |
| `core/kvstream/bringup.cpp` | 1 | 1 | 64 | `rad0050_b16_kv_runtime_contract` |
| `core/mem/vram_budget.h` | 1 | 1 | 189 | `rad0029_rank_own_split` |
| `core/plugin/testplugin/CMakeLists.txt` | 1 | 1 | 189 | `rad0048_abi44_kv_contract` |
| `core/plugin/testplugin/testplugin.cc` | 1 | 1 | 45 | `rad0048_abi44_kv_contract` |
| `core/runtime/kvbind.cpp` | 1 | 1 | 85 | `rad0050_b16_kv_runtime_contract` |
| `core/sched/batch.cpp` | 1 | 1 | 113 | `rad0025_multiseq_pipelined_prefill` |
| `libr4d/r4d_ar_oneshot_2rank_exact.hip` | 1 | 1 | 303 | `rad0017_vtp14_n3_shared_rendezvous` |
| `libr4d/r4d_attn_decode_h256_gqa6.hip` | 1 | 1 | 250 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_attn_paged_h128_gqa4.hip` | 1 | 1 | 39 | `rad0052_b16_kv_geometries` |
| `libr4d/r4d_attn_prefill_h256_gqa6.hip` | 1 | 1 | 203 | `rad0051_b16_kv_kernels` |
| `libr4d/r4d_fp8_layout.cpp` | 1 | 1 | 47 | `rad0046_retained_moe_rows` |
| `libr4d/r4d_hc_bf16.hip` | 1 | 1 | 360 | `rad0008_hc_upmix_rt_sweep` |
| `libr4d/r4d_layout.cpp` | 1 | 1 | 42 | `rad0046_retained_moe_rows` |
| `libr4d/r4d_quant_act_fp8.hip` | 1 | 1 | 42 | `rad0046_retained_moe_rows` |
| `tests/plugin_test.cpp` | 1 | 1 | 63 | `rad0048_abi44_kv_contract` |
| `tests/sched_test.cpp` | 1 | 1 | 75 | `rad0036_prefill_governor` |

## Composed source memberships

| Source | Patch count |
| --- | ---: |
| `radiance` | 34 |
| `radiance-diag` | 37 |
| `radiance-native` | 0 |
| `radiance-routing-evidence` | 35 |
| `radiance-vtp44-evidence` | 38 |
