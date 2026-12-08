---
{}
---

# Tool Disposition — current registry

## Description

This is the current control-plane registry for in-scope tooling. The
registry had 385 rows at TR00 close-out and now records maintained tooling,
current transitional labs, and explicit ownership decisions for supported
compatibility or machine-local paths. Retired lab implementations and moved
run outputs are removed from this live table when they leave `tools/lab/`;
their provenance remains in plan/evidence records and Git history.

This is the maintained disposition authority consumed by
`tools/bigcherry/check.py`. It records ownership decisions; adding a row is optional
and no check requires the table to be complete. Historical, machine-local, moved, or deleted
paths belong in plan/evidence records and Git history rather than as tombstones
in this live table.

The immutable 383-row implementation-start baseline is preserved in the
tracked TR00 evidence bundle at
[`docs/evidence/tooling-rationalisation/TR00/`](../../evidence/tooling-rationalisation/TR00/).
That bundle is historical evidence and is not edited to change current
ownership.

Radiance patches also use `bigcherry --engine radiance patch-promote <id> --evidence @file [--profile-only]`; promotion is not llama.cpp-only. It moves the patch to the configured production set and retires it from every other set and experiment, refusing any source that would lose it. Quality evidence uses the deterministic KL capture in `tools/lab/radiance/helper-kld.json`: record the reference once (`quality.record` plus `quality.corpus`) and then reuse it without those keys.

## Steps

## Detailed Solution & Technical Design

## Code Samples & Guidance

## Files

## Validation

## Effort & Risk

## Standards

## Acceptance Criteria

## Notes

## Rules

- Every in-scope row has exactly one path, one disposition, and one rationale.
- The current registry is the sole live disposition table; do not create a
  second registry in a plan, archive, or new tooling module.
- Every disposition row must name a tracked file in the current checkout; remove or replace the row in the same change that removes or moves the file.
- A move, retirement, graduation, or new lab file requires updating this
  registry, the owning plan/evidence references, and the focused hygiene or
  boundary checks in the same change.
- No implementation was moved or deleted merely to produce the TR00 baseline.
  Historical TR00 rows remain frozen under `docs/evidence/`; current changes
  must update this table without rewriting that evidence.

| Path | Disposition | Intended owner / rationale |
| --- | --- | --- |
| `tools/bigcherry/build/logs.py` | **KEEP** | Build-owned invocation/stage diagnostics and summary persistence (BRBC04); no artifact identity or campaign scheduling ownership. |
| `engines/llamacpp/patches/_template/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0100_cmake_options/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0200_dispatch_hook/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0300_mmq_forced_j/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0400_mmvf_forced_block/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0500_mmf_forced_nwarps/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0600_mmvq_geometry/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0650_mmvq_native_variant/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0700_coverage_counters/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0800_server_shutdown_endpoint/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0810_replay_hit_diagnostics/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0820_measurement_signature_shapes/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0830_split_reduce_telemetry/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/0900_pool_workspace_metrics/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1000_rdna4_mmq_q2k_q6k_fix/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1002_hip_unsafe_math_opt_in/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1003_quantized_cpy_thread_block_fix/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1004_rms_norm_mul_rope_fusion/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1005_prompt_cache_checkpoint_selection/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1100_hi70_direct_op_evidence/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1200_rd19_single_gpu_meta_bypass/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1201_rd20_attn_gate_tp_split/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1202_rd04_bf16_flash_attn_tile/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1203_rd050607_rdna4_wmma_fa_q6k_mmq/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1204_rd08_q6k_mmvq_vdr2/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1205_rd12_paired_mmvq_dual_output/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1206_rd13_mul_mat_add_view_fusion/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1207_rd17_moe_topk_down_fold/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1208_rd21_gfx1151_mmvq_nwarps_table/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1209_rd22_integrated_gpu_host_buffer_backout/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1210_rd26_bitidentical_decode_verify_standalone/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1215_rd394041_amd_stream_moe_overlap/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1216_rd43_concurrent_join_fusion_guard/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1217_rd44_graph_opt_default_rdna35/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1221_rd50_gdn_chunked_recurrence/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1222_hi67_deterministic_test_backend_ops_seed/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1223_hi67_machine_readable_correctness_metrics/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1224_hi18_reduce_correctness_probe/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1225_hi85_nccl_heterogeneous_arch_guard/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1230_hip_autotune_inspect/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1231_hi14_graph_capture_lifecycle_evidence/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1232_hi81_windows_cxx_hipcc_flags_reach_compile/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1233_rd73_stable_graph_cache_key/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1234_rd58_pin_state_buffer_multigpu_restore/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1236_hi105_deterministic_mul_mat_id_ids/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `engines/llamacpp/patches/1237_rd30_moe_mmq_compact_grid/patch.py` | **PACKAGE-LOCAL** | Patch-owned implementation or validation; maintain package-only production layout and refine in TR06. |
| `tools/bigcherry/__init__.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/__main__.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/analysis/candidate_report.py` | **KEEP** | Maintained analysis implementation; invoke with `PYTHONPATH=tools python -m bigcherry.analysis.candidate_report`. |
| `tools/bigcherry/check.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/device_state_validate.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/doctor.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/e2e_smoke_campaign.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/e2e_smoke_report.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/generalise.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/graph_lifecycle_evidence.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/hi16_forced_native_parity.py` | **GRADUATE** | Generic native-versus-forced parity mechanics; extract behind a maintained correctness API without retaining HI16 naming. |
| `tools/bigcherry/hi18_run_corpus.py` | **TRANSITIONAL** | HI18-specific corpus runner; separate reusable reduction correctness from plan-specific corpus data before graduation. |
| `tools/bigcherry/hi80_generate_correctness_evidence.py` | **GRADUATE** | Generic correctness-evidence generation mechanics; extract behind the maintained evidence API before retiring historical entrypoint. |
| `tools/bigcherry/identity_separation.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/inventory.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/lifecycle.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/moe_hostile_routing_sweep.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/moe_routing_gen.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/parity_loaders.py` | **TRANSITIONAL** | Historical parity/cutover helper; retain until permanent invariant ownership and zero-caller proof. |
| `tools/bigcherry/parity.py` | **TRANSITIONAL** | Historical parity/cutover helper; retain until permanent invariant ownership and zero-caller proof. |
| `tools/bigcherry/patcher.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/pin_transition.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/pool_protocol.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/rank_replay.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/re14_real_run.py` | **TRANSITIONAL** | Historical acceptance harness; preserve campaign/artifact invariants before retirement. |
| `tools/bigcherry/recipes.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/release_validate.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/replay_build_audit.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/replay_cache.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/rocprof.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/transform_loader.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/transform_records.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/bigcherry/vk_autotune_types.py` | **MOVE** | Maintained product or shared foundation; move mechanically during TR03/TR04/TR09/TR10. |
| `tools/lab/ar-accuracy/gates.py` | **TRANSITIONAL** | `ar-accuracy` lab topic file (see `tools/lab/ar-accuracy/README.md`); experiment-only, disposed per that README. |
| `tools/lab/ar-accuracy/kld.sh` | **TRANSITIONAL** | `ar-accuracy` lab topic file (see `tools/lab/ar-accuracy/README.md`); experiment-only, disposed per that README. |
| `tools/lab/ar-accuracy/queue-ar-accuracy.sh` | **TRANSITIONAL** | `ar-accuracy` lab topic file (see `tools/lab/ar-accuracy/README.md`); experiment-only, disposed per that README. |
| `tools/lab/ar-accuracy/queue-kld-adaptive.sh` | **TRANSITIONAL** | `ar-accuracy` lab topic file (see `tools/lab/ar-accuracy/README.md`); experiment-only, disposed per that README. |
| `tools/lab/ar-accuracy/queue-kld-decode.sh` | **TRANSITIONAL** | `ar-accuracy` lab topic file (see `tools/lab/ar-accuracy/README.md`); experiment-only, disposed per that README. |
| `tools/lab/bump-validation/run_bump_validation.py` | **KEEP** | RHA12: standing bump-validation matrix (PIN_BUMP.md step 5/6) -- builds fresh at the current pin and launches the real production runtime-profiles across every real GPU individually plus the real dual-XTX multi-GPU topology; run on every future bump, not a one-shot experiment. |
| `tools/lab/bump-validation/smoke_worker.py` | **KEEP** | RHA12: the real per-cell delegate_argv worker run_bump_validation.py's runtime-matrix cells launch -- reuses ServerRunner to actually start each server, wait for /health, send one real completion, and shut down cleanly; part of the same standing bump-validation tool, not a one-shot experiment. |
| `tools/lab/cross-engine/probe-openai.py` | **TRANSITIONAL** | `cross-engine` lab topic file (see `tools/lab/cross-engine/README.md`); experiment-only, disposed per that README. |
| `tools/lab/cross-engine/probes-compare.py` | **TRANSITIONAL** | `cross-engine` lab topic file (see `tools/lab/cross-engine/README.md`); experiment-only, disposed per that README. |
| `tools/lab/cross-engine/run-quality-27b.sh` | **TRANSITIONAL** | `cross-engine` lab topic file (see `tools/lab/cross-engine/README.md`); experiment-only, disposed per that README. |
| `tools/lab/default-on/smoke-0910.sh` | **TRANSITIONAL** | `default-on` lab topic file (see `tools/lab/default-on/README.md`); experiment-only, disposed per that README. |
| `tools/lab/default-on/xmodel-ab.sh` | **TRANSITIONAL** | `default-on` lab topic file (see `tools/lab/default-on/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/dflash-accept-iso.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/dflash-depth.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/drafter-files.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/fetch-drafters.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/probe-27b.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/queue-27b-cpuroot.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/queue-27b-detail.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/queue-27b-dflash.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/dflash/queue-27b-q4.sh` | **TRANSITIONAL** | `dflash` lab topic file (see `tools/lab/dflash/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/_anchor_diff.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/abba-depths.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ahead-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ar-boundary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ar-prefill-stats.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ar-segment.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ar-trace.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/attn-maxctx.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/balance-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/census-run.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chain-serial.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chunk-nomtp-diag.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chunk-nomtp-diag2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chunk-nomtp.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chunk-prof.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/chunk-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/combined-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/cross-model-rel.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ctx-fit-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/deploy-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/determinism.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/draft-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/draft-quant.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/draft-timing-summary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/draft27b-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/draft27b-single.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/expert-6900-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/expert-offload-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/expert-place.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/fa-sparse-backend-test.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/fit-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/fit-sweep-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/fixed-ts-ctx-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/flash-fidelity.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/flash-prefill-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/flash-prefill-env-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/flash-probs-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gap-api-calls.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gather-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gather-numeric.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gather-ref.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gather-retest.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gather-v2-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gdb-wrap.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gemma-iso.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/gpu-usage-sampler.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/graph-memlog.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/graph-trace-diff.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/graphs-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/hang-watch.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/indexer-backend-test.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/kernel-gap-stats.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/kernel-overlap-stats.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/kernel-step-census.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/kpool-ab-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/kpool-parity.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/layout-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/long-ctx-fit.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/long-ctx-profile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/mask-ref.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/mask-ref2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/maxctx-f16k.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/maxctx-search-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/maxctx-search.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/maxctx-search.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/meta-timing-summary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/mixed-batch-test.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/mmid-range-test.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/mmq-variant-census.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/moe-copy-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/native-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/page-cache-fraction.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/prefill-kernel-table.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/prefill-provider-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/probes-compare.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/probs-compare.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/prod27b-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/profile-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/q81-trace-run.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1301-widths.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1302-deepfill.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1303-deepfill.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1326.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1327.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1330.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1330e.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-1356-race-bisect.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-27b-pairs.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-accuracy-off-switches.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ahead-ctl.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ahead-gate.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ahead-pmin.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ahead-screen.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-alloc-top.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-apitrace.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-arena-content.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-attn-maxctx-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-attn-maxctx.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-balance-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-boundary-arms.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-bump-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-bump-census.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-bump-phases.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-bump-smoke.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-bump-v5.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-checkpoint-arms.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk-confirm.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk-prof.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk-ub1024.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk3.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk7-diag.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk7-diag2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk7.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk8.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-chunk9.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-combined-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ctx-fit-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-decode-acceptance.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-default-on.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-defaults.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-deploy-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-determinism.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-determinism2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-determinism3.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-determinism4.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-determinism5.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-dflash-depth.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-draft-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-draft-host.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-draft-quant.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-env-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-expert-6900.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-expert-cpu.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fa-default.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fit-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fit-probe2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fit-sweep-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-flash-ar-trace.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-flash-ar.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-flash-cpuroot.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-flash-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fmtp-calib.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fmtp-calib2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-fusion-quick.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gate0.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-numeric-2gpu.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-numeric-f16.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-numeric.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-ref.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-v2-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-gather-v2-quick.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-graphs-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-indexer-tile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-kpool-ab-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-kpool-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-kpool-parity-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-kpool-parity.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-long-ctx-decode.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-long-ctx-fit.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-long-ctx-perf.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-long-ctx-profile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maskref.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maskref2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maxctx-f16k-vram.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maxctx-f16k.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maxctx-search-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-maxctx-search.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-meta-mem.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-router-splitk.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-split-cache-evict.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-promotion-followups.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-promotion-followups-2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-meta-timing.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-moe-cache.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-moe-copy.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-moe-ep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-moe-range.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-native-1333.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-native-flash.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-p27b-3.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-p27b.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-patch-ablation.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-peak.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-pmin-screen.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-prbe115-quick.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-prefill-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-prefill-profile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-prefill-providers.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-profile-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-promote.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-q81-trace.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-qfp21-dflash.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-qfp21.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-rccl-algo-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-rccl-screen.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-release-smoke.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-rerun-0910.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-rescreen.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-router-with-evict.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-routing.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-sched-split.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-smoke-v5.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-sparse-fa.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-sparse-proof.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-submit-perf.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-submit-split.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-synctrace.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-threeway.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-threshold-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-topk-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-trim-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ts-skew-quick.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ts23-ctx-probe.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ub-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-ubchunk.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1295.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1304.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1305.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1306.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1307.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1308.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1309.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1310.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-1311.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-balance.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-dg.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-dg2.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-fusion-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-fusion-ab3.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-profile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-q81b.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v2-q81c.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v3-1312.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v3-1312c.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v3-1313.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v3-1314.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v4-abba.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v5-abba.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v5b-abba.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v6-ub.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-v7.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/queue-vecq-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/quick-ab-depth.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/quick-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/rank-census.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/rccl-algo-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/review-with-model.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/routing-profile.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/sched-split-summary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/smoke-models.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/spec-timing-summary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/submit-timing-summary.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/submit-timing-table.py` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/sync-tracer.c` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/threshold-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/topk-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/trim-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ub-1330.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ub-chunk.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ub-peak.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ub-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/ubchunk-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/v7-sweep.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/vecq-ab.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/flash-next/wait-gpus-free.sh` | **TRANSITIONAL** | `flash-next` lab topic file (see `tools/lab/flash-next/README.md`); experiment-only, disposed per that README. |
| `tools/lab/hi24-slice-a/verify_slice_a.py` | **TRANSITIONAL** | RA13 plan-owned lab implementation retained behind the documented compatibility wrapper until that entry point is retired. |
| `tools/lab/hi34-residency-gates/residency_gates.py` | **TRANSITIONAL** | RA12 plan-owned lab implementation retained behind the documented compatibility wrapper until that entry point is retired. |
| `tools/lab/hip-probes/hip_overlap_probe.cpp` | **TRANSITIONAL** | `hip-probes` lab topic file (see `tools/lab/hip-probes/README.md`); experiment-only, disposed per that README. |
| `tools/lab/hip-probes/rccl_stagger_probe.cpp` | **TRANSITIONAL** | `hip-probes` lab topic file (see `tools/lab/hip-probes/README.md`); experiment-only, disposed per that README. |
| `tools/lab/hip-probes/run-rccl.sh` | **TRANSITIONAL** | `hip-probes` lab topic file (see `tools/lab/hip-probes/README.md`); experiment-only, disposed per that README. |
| `tools/lab/hip-probes/run.sh` | **TRANSITIONAL** | `hip-probes` lab topic file (see `tools/lab/hip-probes/README.md`); experiment-only, disposed per that README. |
| `tools/lab/native-vs-patched/server-ab-adaptive-switch-mtp.json` | **TRANSITIONAL** | `native-vs-patched` lab topic file (see `tools/lab/native-vs-patched/README.md`); experiment-only, disposed per that README. |
| `tools/lab/native-vs-patched/server-ab-adaptive-switch.json` | **TRANSITIONAL** | `native-vs-patched` lab topic file (see `tools/lab/native-vs-patched/README.md`); experiment-only, disposed per that README. |
| `tools/lab/native-vs-patched/server-ab-adaptive-switch64k.json` | **TRANSITIONAL** | `native-vs-patched` lab topic file (see `tools/lab/native-vs-patched/README.md`); experiment-only, disposed per that README. |
| `tools/lab/patch1000/patch1000_verification.py` | **TRANSITIONAL** | PA43: patch 1000 backend-ops/llama-bench verification helpers moved verbatim out of `bigcherry.patch.validation_campaign` (never dispatched by the production CLI); loaded by path from `run_pa35_step1.py` and `tools/tests/patch/test_patch1000_verification.py`. |
| `tools/lab/patch1000/run_pa35_step1.py` | **TRANSITIONAL** | PA35 step 1: one-off gfx1201 hardware-evidence driver for patch 1000 (control vs subject backend-ops Q2_K/Q6_K correctness + perf); per GPT `req_71c1aaa166f446a1`, deliberately not shared production code. |
| `tools/lab/plan-qualification/activation-check.sh` | **TRANSITIONAL** | Plan-qualification activation probe used only by the legacy qualification queue; retire with that queue at jobs cutover. |
| `tools/lab/plan-qualification/after.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/compose-apply.py` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/contention_check.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/cooldown.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/legacy-part.py` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/linux-test-suite.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/locked-run.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/make-serial-2.sh` | **TRANSITIONAL** | Writes the second plan-qualification job batch from environment-provided host paths. |
| `tools/lab/plan-qualification/noise.py` | **TRANSITIONAL** | Per-round paired-lane view (outlier rounds, per-arm CV) for campaign noise triage. |
| `tools/lab/plan-qualification/pcie-link-check.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/pcie-retrain-job.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/preflight-fire.sh` | **TRANSITIONAL** | Plan-qualification firing gate; owns host/GPU locking and delegates one traced activation probe. |
| `tools/lab/plan-qualification/profile_run.sh` | **TRANSITIONAL** | PVPS10 kernel-coverage profile wrapper (queue `PROFILE` job type) over `bigcherry.patch.campaign.profile`. |
| `tools/lab/plan-qualification/queue-linux-tests.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/queue.sh` | **TRANSITIONAL** | Sequential per-GPU-lane runner for plan-qualification campaign jobs (restartable; skips finished runs). |
| `tools/lab/plan-qualification/retry-all.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/retry-failed.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/run_campaign.sh` | **TRANSITIONAL** | RDNA/nasone plan implementation loop: one-GPU validation-campaign launcher with host paths from env and output under work/; graduate into a campaign CLI verb or archive when the loop ends. |
| `tools/lab/plan-qualification/summarize.py` | **TRANSITIONAL** | One-line-per-run summary of plan-qualification campaign results (checks, lane effects, contract verdicts). |
| `tools/lab/plan-qualification/syntax-check.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/thermal-log.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/topk_backend_sampling_check.sh` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/withdraw_discarded.py` | **TRANSITIONAL** | `plan-qualification` lab topic file (see `tools/lab/plan-qualification/README.md`); experiment-only, disposed per that README. |
| `tools/lab/plan-qualification/work-root.sh` | **TRANSITIONAL** | Resolves the campaign work root (env var, else environment.local.toml [env], else work/) for the plan-qualification scripts. |
| `tools/lab/prbe20-rd26-bisect/bisect_ubatch.py` | **TRANSITIONAL** | `prbe20-rd26-bisect` lab topic file (see `tools/lab/prbe20-rd26-bisect/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/ar-timeline.py` | **TRANSITIONAL** | `radiance` lab topic file; analysis for rad0023 (R4D_AR_TIMELINE): per-rank push, wait and fold of the one-shot all-reduce by message size, and the round trip and late peer across ranks. |
| `tools/lab/radiance/ar-ts-timeline.py` | **TRANSITIONAL** | `radiance` lab topic file; analysis for rad0031 (R4D_AR_TIMELINE two-shot phases): per-rank send, wait, fold and assemble of the three-rank two-shot all-reduce by message size (VTP36). |
| `tools/lab/radiance/heat-placement/record_heat_series.py` | **TRANSITIONAL** | `radiance` lab topic file; copies the live route-count file to a numbered series while a server runs, so the placement policy can be replayed offline with the component's r3_policy_replay (RHP16). |
| `tools/lab/radiance/heat-placement/balance_score.py` | **TRANSITIONAL** | `radiance` lab topic file; offline, GPU-free scorer for the predicted helper balance of the alternation against a per-layer cost split (RAD06/RHP). |
| `tools/lab/radiance/heat-placement/trace_report.py` | **TRANSITIONAL** | `radiance` lab topic file; reads the helpers' TRACE lines and reports local work, exposed helper wait and helper time per lane (RAD06/RHP). |
| `tools/lab/radiance/heat/perf51.rank0.heat` | **TRANSITIONAL** | `radiance` lab data file (see `tools/lab/radiance/heat/README.md`); raw rank-0 expert routing counts recorded by run perf51. |
| `tools/lab/radiance/heat/perf51.rank0.hot-first` | **TRANSITIONAL** | `radiance` lab data file; hot-first expert ranking read by `helper-ab.json` through `R3_MOE_WORKER_HEAT`. |
| `tools/lab/radiance/heat/flashnext-mixed.rank0.heat` | **TRANSITIONAL** | `radiance` lab data file (see `tools/lab/radiance/heat/README.md`); raw rank-0 expert routing counts recorded on the Flash-Next four-card layout under a mixed code-and-documentation workload. |
| `tools/lab/radiance/heat/flashnext-mixed.hot-first` | **TRANSITIONAL** | `radiance` lab data file; hot-first ranking of `flashnext-mixed.rank0.heat`, the `--heat` seed for the Flash-Next layouts. |
| `tools/lab/radiance/helper-gemm-counters.sh` | **TRANSITIONAL** | `radiance` lab topic file; collects the helper grouped-GEMM hardware counters for one captured request set (RAD06); pending equivalent MEN14 managed moe-harness commands (former MEN21; not yet delivered).
| `tools/lab/radiance/small_capture.py` | **TRANSITIONAL** | `radiance` lab topic file; derives small-lane (decode-sized) helper captures from real large-lane captures for the replay sweep (RAD06); pending equivalent MEN14 managed moe-harness commands (former MEN21; not yet delivered).
| `tools/lab/radiance/helper-capture.sh` | **TRANSITIONAL** | `radiance` lab topic file; records real helper requests (format 2: quantised activations) for the replay sweep, one server cell (RAD06). |
| `tools/lab/radiance/host-pull.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD49 step 1: streams reads of mapped host memory on one card, the competing host-link load for r3-arbench. |
| `tools/lab/radiance/r3-arbench.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD49 step 1: the two-rank cross-card exchange alone (libr3's pinned-host-memory ar_hc_write / all_reduce ABI rows), exact and wht6, per message size. |
| `tools/lab/radiance/rad49-arbench.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD49 step 1 runner: takes the gpu lease, builds r3-arbench and host-pull against a build's ABI, times the XTX exchange with the R9700 idle and pulling. |
| `tools/lab/radiance/s8-calibrate.py` | **TRANSITIONAL** | RSC11 S13: lease-gated lab hardware sweep driver that records raw S8 candidate evidence and emits P2-compatible measurement run files; inactive until v2 hardware runner is qualified. |
| `tools/lab/radiance/s8-rebind.py` | **KEEP** | RSC11 S13: auditable fail-closed old-to-new build calibration rebind entrypoint with immutable scope/commit/path evidence, never wildcard values. |
| `tools/lab/radiance/ci_ccache.py` | **KEEP** | BU01: produces/imports fingerprinted CI compiler cache archives only after SHA-256 and compiler/ROCm identity verification; lab build optimisation. |
| `tools/lab/radiance/unit_asm_compare.py` | **KEEP** | RCS29: compares the device assembly two plugin builds produce for the same libr4d unit (a libr3d-bc unit through the shim against libr3's build of it), normalising only the per-unit cuid symbol and the .file/.ident lines; a lab qualification at one pin, re-run after a pin, shim or compiler change. |
| `tools/lab/radiance/seed-ci-ccache.sh` | **KEEP** | BU01: lab wrapper for verified CI ccache import with the canonical shared work root and ROCm environment. |
| `tools/lab/radiance/fetch-release-bundle.sh` | **KEEP** | BU01/MEN27: lab entry point for verified stock-pin release bundle reuse, with fail-closed compiler fallback. |
| `tools/lab/radiance/fetch_release_bundle.py` | **KEEP** | BU01/MEN27: downloads a release's CI-made runtime bundle, verifies it against its published receipt and restores it. |
| `tools/lab/radiance/lab-build.sh` | **TRANSITIONAL** | `radiance` lab topic file; sourced by radiance lab scripts: builds the production Radiance lab lane with the hand-off, or reuses a build whose recorded engines/radiance + config source trees match the checkout (a lab-script-only change does not rebuild). |
| `tools/lab/radiance/lab-env.sh` | **TRANSITIONAL** | `radiance` lab topic file; sourced by radiance lab scripts: ROCM_PATH (default: the host rocm-root) and the engine/helper device ordinals come from the environment settings instead of literals in scripts. |
| `tools/lab/radiance/rad25-event-wake.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD25 harness: small-lane completion observed by yield spin vs a blocking HIP event, with an engine thread releasing pre-queued stream waits at decode cadence; reports starvation and lane CPU. |
| `tools/lab/radiance/rad25-event-wake.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for rad25-event-wake.cpp on the first gfx1100 in the device inventory, alternating modes over several cadences. |
| `tools/lab/radiance/rad25-spin-window.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD25: runs rad25-event-wake.sh at long periods to find where a blocking HIP event wait stops spinning. |
| `tools/lab/radiance/pwr01-baseline.sh` | **KEEP** | PWR01 standing power baseline: native `bc-serve serve flashnext-4gpu --run-dir`, typed power-profile admission and verified stop. Per-GPU board/CPU RAPL samples, phases and joules per token are preserved; measured hardware equivalence remains gated on S15. |
| `tools/lab/radiance/pwr03-ecore-ab.sh` | **TRANSITIONAL** | `radiance` lab topic file; PWR03: helper processes on the CPU's efficiency cores (taskset through HELPER_WRAP, efficiency cores read from the kernel generically (cpu_capacity, else the hybrid PMU)) against default placement, by package power and tok/s. |
| `tools/lab/radiance/rad25-spin-window-sdks.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD25: the blocked-wait spin-window sweep once per ROCm SDK declared for the host (rocm-sdks), to see whether any runtime sleeps sooner. |
| `tools/lab/radiance/pwr01-soak.sh` | **TRANSITIONAL** | `radiance` lab topic file; PWR02 stability soak: pwr01-baseline.sh with 10-minute phases for sustained load at a power setting. |
| `tools/lab/rsc30-reply-stability/analyze_repeat.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); offline comparison of every turn of a repeat run against a reference run (differing turns, first differing token). |
| `tools/lab/rsc30-reply-stability/analyze_start.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); one full-driver start against the stock reference, appended to a series file (deviating turns, time to first deviation). |
| `tools/lab/rsc30-reply-stability/exact2.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); restore correctness driver: six conversations, push-out by long competitors, a precondition that each session is off the card, returns compared with a tier-off reference at equal cached counts. |
| `tools/lab/rsc30-reply-stability/guard.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs a command with a MemFree gate and a swap guard that stops the server with bc-serve stop. |
| `tools/lab/rsc30-reply-stability/make-arms.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); generates the full-pool tier-off, overlap and overlap+verify arm YAMLs from the shipped config. |
| `tools/lab/rsc30-reply-stability/powercheck.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); read-only check of every card power cap and voltage offset against its default. |
| `tools/lab/rsc30-reply-stability/recall/facts.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); planted facts and scorer (right, near, wrong, invalid) for the recall check. |
| `tools/lab/rsc30-reply-stability/recall/recall.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); repeat and planted-fact recall driver (raw and chat modes) against a served release. |
| `tools/lab/rsc30-reply-stability/recall/run-prod.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs recall.py against the installed production release under one gpu lease. |
| `tools/lab/rsc30-reply-stability/repeat.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); six 40K conversations, one request at a time, two passes (or pass A only) compared with a reference run. |
| `tools/lab/rsc30-reply-stability/run-exact2.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs exact2.py under one gpu lease, the swap guard and a power check. |
| `tools/lab/rsc30-reply-stability/run-one.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs one repeat.py start under its own gpu lease and the swap guard. |
| `tools/lab/rsc30-reply-stability/run-series5.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); five starts of one arm with per-start checks of the engine log power lines and the serve log apply line. |
| `tools/lab/rsc30-reply-stability/run-slim.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs slim.py starts under their own leases with the per-start power checks and the watts sampler. |
| `tools/lab/rsc30-reply-stability/sampler.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); read-only amd-smi sampler: board watts, gfx clock and temperatures per card, with a summary. |
| `tools/lab/rsc30-reply-stability/series.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); interleaved stock, known-bad control and candidate starts of the full driver, with a validity rule for the controls. |
| `tools/lab/rsc30-reply-stability/slim-wrap.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); runs a command with the read-only sampler beside it. |
| `tools/lab/rsc30-reply-stability/slim.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); a subset of the first pass requests of repeat.py, each reply compared as it arrives (optional shorter prompts and concurrent conversations). |
| `tools/lab/rsc30-reply-stability/sstart.sh` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); one full-driver start for series.sh: lease, guard, power checks, analysis row. |
| `tools/lab/rsc30-reply-stability/variants.py` | **TRANSITIONAL** | `rsc30-reply-stability` lab topic file (RSC30); groups the alternative replies a turn takes across runs. |
| `tools/lab/radiance/pwr02-xtx-sclk-sweep.sh` | **TRANSITIONAL** | `radiance` lab topic file; PWR02: from the workstation, sets the XTX helpers' max shader clock (OD_SCLK) level by level through sudo on the lab host and runs pwr01-baseline.sh at each, restoring the default afterwards. |
| `tools/lab/radiance/rad26-wake-bench.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD26 harness: GPU-published request waking a CPU thread by yield spin vs hipLaunchHostFunc + futex, round trip on the GPU clock, and the engine-stream cost of a host callback. |
| `tools/lab/radiance/rad26-wake-bench.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for rad26-wake-bench.cpp on the gfx1201 card from the device inventory. |
| `tools/lab/radiance/rad32-build.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD32 runner: builds the checkout's radiance pin with the helper hand-off on the lab host. |
| `tools/lab/radiance/rad32-r3-selftest.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD32 runner: builds and runs libr3's kernel selftest on a gfx1100 card against the checkout's radiance pin. |
| `tools/lab/radiance/rad32-perf.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD32 runner: 27B two-XTX (engine-bench) and Flash-Next (pwr01-baseline) rates on the checkout's radiance pin, against the recorded v1.9.0 numbers. |
| `tools/lab/radiance/rad32-wmma-exact.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD32 probe: exactness of the gfx11 bf16 WMMA sum of small E4M3 x E2M1 products. |
| `tools/lab/radiance/rad32-wmma-exact.sh` | **TRANSITIONAL** | `radiance` lab topic file; builds and runs the exactness probe on a gfx1100 card. |
| `tools/lab/radiance/rad29-compact-test.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD29 runner: builds route_compact_test and runs equivalence + timing on one GPU per architecture from the device inventory. |
| `tools/lab/radiance/rad20-liveness-check.sh` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 helper liveness normal-path check: idle-power gate plus the Flash-Next speed A/B against origin/main, devices from the host's environment settings. |
| `tools/lab/radiance/rad20-decode-client.py` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 client: N prompt slices of a text file to a radiance server, recording the server timings (prefill/decode rates, MTP draft_n / draft_n_accepted) and a hash of each generated text, for prompt-by-prompt arm comparison (the bench tg128 shape). |
| `tools/lab/radiance/rad20-profile-analyse.py` | **TRANSITIONAL** | `radiance` lab topic file; analysis for rad20-burst-profile.sh: per-kernel durations, queue launch gaps, per-request helper/wait times and busy clocks, main vs burst. |
| `tools/lab/radiance/rad20-queue-warm.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 harness: placeholder HSA queues switched active/inactive through AMDKFD_IOC_UPDATE_QUEUE (0%/100%), measuring kernel-chain dispatch gaps, toggle cost and idle hold per mode (base, active, parked). |
| `tools/lab/radiance/rad20-queue-warm.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for rad20-queue-warm.cpp on one GPU (RAD20_GPU_BDF): builds it, runs the three modes and samples hold power with amd-smi. |
| `tools/lab/radiance/rad20-cp-snapshot.sh` | **TRANSITIONAL** | `radiance` lab topic file; read-only AMD UMR snapshots of CP/GRBM status registers on one GPU (RAD20_GPU_BDF, UMR) through idle, empty, pending-barrier, released and destroyed phases of rad20-mes-idle, plus decoded busy bits; writes nothing to the GPU. |
| `tools/lab/radiance/rad20-mes-idle.cpp` | **TRANSITIONAL** | `radiance` lab topic file; standalone HSA reproducer for the gfx1100 MES idle-power defect (a pending AQL BARRIER_AND keeps the GPU at 100% GFX / ~95 W); modes empty, drained, pending (+release); no GPU kernel. |
| `tools/lab/radiance/rad20-mes-idle.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for rad20-mes-idle.cpp: GPU from RAD20_GPU_BDF, records kernel/firmware/ROCm, samples power/GFX/clock with amd-smi, writes samples.csv and results.json; changes no host setting. |
| `tools/lab/radiance/rad20-barrier-wake.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 option B measurement: wake latency on an XTX queue of an AQL BARRIER_AND on an HSA signal vs hipStreamWaitValue32, released by an R9700 kernel or a host store, single process and two processes (IPC signal); experiment-only, nothing in production uses it. |
| `tools/lab/radiance/rad20-barrier-wake.sh` | **TRANSITIONAL** | `radiance` lab topic file; builds rad20-barrier-wake.cpp, checks the GPUs are idle and runs the single and two-process cases for back-to-back, pending and cold schedules (RAD20 option B). |
| `tools/lab/radiance/helper-ab.json` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); ab-benchmark server configuration example for the R9700 engine with two XTX helper sidecars (R3_MOE_WORKER_ROWS 0 vs 1, MEN11). |
| `tools/lab/radiance/helper-combine-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; measures whether a CPU combine of the two XTX helpers' bf16 partials beats the R9700 reading both over its link (RAD18). |
| `tools/lab/radiance/helper-combine-kld.json` | **TRANSITIONAL** | Native arms (`native-arms/`, recipes in `native-arms.json`) scored by `bc-serve quality` against a stored reference; hardware confirmation pending. `radiance` lab topic file; KLD gate for R3_MOE_WORKER_COMBINE (combine off / engine-side rounding only / combine on) against the recorded two-XTX reference (RAD18). |
| `tools/lab/radiance/helper-kld.json` | **TRANSITIONAL** | Native arms (`native-arms/`, recipes in `native-arms.json`) scored by `bc-serve quality` against a stored reference; hardware confirmation pending. `radiance` lab topic file (see `tools/lab/radiance/README.md`); ab-benchmark server configuration example for KL quality of the R9700 + two-XTX-helper layout (quality_only, records the exact two-XTX reference on first use, MEN11). |
| `tools/lab/radiance/heat-placement/heat_mock.mjs` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/heat-placement/README.md`); deterministic CPU-only heat/ownership mock for RHP01-RHP06 planning. |
| `tools/lab/radiance/build.sh` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/fetch-gcc14.sh` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/capture_upgrade.py` | **TRANSITIONAL** | `radiance` lab topic file; upgrades Flash-Next worker captures from version 2 to 3 in place (RAD13). |
| `tools/lab/radiance/fastbuild.sh` | **TRANSITIONAL** | `radiance` lab topic file; incremental rebuild of the moe worker and libr3moe inside an existing lane build for the edit-test loop (seconds instead of a fresh 25-minute lane build). |
| `tools/lab/radiance/tp-profile-split.py` | **TRANSITIONAL** | `radiance` lab topic file; analysis for tp-profile.sh: per rank, the share of `--profile-ops` device time in trunk compute, the drafter and collectives, and the top trunk ops with all layers summed. |
| `tools/lab/radiance/tp-profile.sh` | **TRANSITIONAL** | `radiance` lab topic file; profiles a server with `--profile-ops` over fixed decode and prefill workloads, a fresh start each, and splits the time per rank with tp-profile-split.py. |
| `tools/lab/radiance/w4-replay-hash.sh` | **TRANSITIONAL** | `radiance` lab topic file; replays real Flash-Next captures in one worker process and prints a hash of the result bytes, so a baseline and a candidate build can be compared for bit identity (RCS05). |
| `tools/lab/radiance/libr4d_bc_selection.py` | **TRANSITIONAL** | `radiance` lab topic file; rad-kbench with libr4d-bc ahead of libr4d on a container; fails unless libr4d-bc's row ran, every case passed and no libr4d row of the op ran (RUM32). |
| `tools/lab/radiance/shape_container.py` | **TRANSITIONAL** | `radiance` lab topic file; slices a checkpoint to a chosen FFN width and converts it with the production converter, so rad-kbench reaches per-rank shapes no whole container has (RUM33). |
| `tools/lab/radiance/kbench_compare.py` | **TRANSITIONAL** | `radiance` lab topic file; pairs two rad-kbench reports by geometry and prints the device-time ratio per case and per band of row count (RUM33). |
| `tools/lab/radiance/kbench_sweep.py` | **TRANSITIONAL** | `radiance` lab topic file; lists, card-free, which ops each model container's graph reaches and which kernel libraries have a row for them, benches the chosen ops per container and library arm, and tables the per-op, per-row-band time ratio and rel_l2 of two arms (RUM34). |
| `tools/lab/radiance/kernel_catalog.py` | **TRANSITIONAL** | `radiance` lab topic file; collects the kernel catalogue data (selected row, library, alternatives and their time ratio per op, shape class and row band) from rad-kbench sweep reports into `kernel-catalog.json` (RUM34). |
| `tools/lab/radiance/profile_diff.py` | **TRANSITIONAL** | `radiance` lab topic file; the per-rank top ops of a `--profile-ops` window, as the difference of the first and last cumulative dumps in an engine log (RUM34). |
| `tools/lab/radiance/rum33_window.sh` | **TRANSITIONAL** | `radiance` lab topic file; the single card window for RUM32/RUM33: tile bench libr3 vs libr3d, the R9700 libr4d-bc selection check and the registry-rows replay with an issued-kernel check. |
| `tools/lab/radiance/replay-kernel-time.sh` | **TRANSITIONAL** | `radiance` lab topic file; replays real captured requests in one worker process under rocprofv3 and prints per-kernel call count and mean GPU time, per configuration and per device (RAD14). |
| `tools/lab/radiance/kbench_statistics.py` | **TRANSITIONAL** | KAB01/H03 pure paired-block statistics; host tests in test_kbench_ab.py, no runtime consumer. Retire or graduate with kbench_ab.py. |
| `tools/lab/radiance/kbench_evidence.py` | **TRANSITIONAL** | RUM19 H10 / KAB01: card-free atomic evidence bundles, portable reviewed receipts and serial shared-card L0–L3 budget math; lab-only, no runtime consumer or activation. Reconcile with the existing campaign evidence owner at ladder graduation; retire with the ladder experiment if not graduated. |
| `tools/lab/radiance/kbench_route_fixture.py` | **TRANSITIONAL** | RUM19 H04 / KAB01: card-free decoder for the worker route capture format into a typed, validated manifest (bounded reads, source and content digest binding, explicit byte order, per-section hashes, named refusals); lab-only, no runtime consumer or route injection. Retire or graduate with kbench_ab.py. |
| `tools/lab/radiance/kbench_power.py` | **TRANSITIONAL** | RUM19 H11 pure shared power adapter; consumes existing stress telemetry, emits scoped energy receipts through H10 evidence APIs; no sampler or power writes. |
| `tools/lab/radiance/config_reach.py` | **TRANSITIONAL** | `radiance` lab topic file; card-free `rad-info -v` over every container the shipped serving configs name, tabulating weight encodings, architecture, tp, KV dtype and kernel list, to show which kernel families a config can reach (RCS29). |
| `tools/lab/radiance/kbench_step.py` | **TRANSITIONAL** | `radiance` lab topic file; combines radiance's declared graph (`--debug-graph --debug-selection`) with rad-kbench device times at the model's real shapes into each op's share of a forward pass at a chosen step size (shape harness). |
| `tools/lab/radiance/image_probe.py` | **KEEP** | MRC06 native-owner-scoped image probe; exact pixels and observed result are MRC01 blobs, --out is digest-only. |
| `tools/lab/radiance/kbench_ab.py` | **TRANSITIONAL** | `radiance` lab topic file; runs `rad-kbench --timing-only` one op at a time for two sides (kernel libraries or builds) on one recorded fixture, with a caller-sized timeout and a flushed progress line per op, a one-op `probe` to size a run, `--resume`, and a `compare` that joins per-op reports on op, kernel, full geometry and step size, lists one-sided rows and missing ops, never counts a divergent or unverified case as a win and takes the noise bound from an A-again repeat (KAB01). Caller holds the gpu lease. |
| `tools/lab/radiance/gfx1030/link_and_bandwidth.hip` | **TRANSITIONAL** | `radiance` lab topic file; measures a host round trip (5/30/300 KB) and read bandwidth on a card, used for the 6900 XT drafter assessment (RAD16). Build: hipcc --offload-arch=gfx1030 -O2. |
| `tools/lab/radiance/flashnext-parity.sh` | **KEEP** | Native Flash-Next measurement launcher; publishes one immutable MRC01 record per completed launch with no record-disable option. Shell baseline and compare commands call `bigcherry results` over verified launch SHA receipts. No second summary writer. Hardware equivalence remains a leased gate. |
| `tools/lab/radiance/gate-e.sh` | **KEEP** | Gate E for one published radiance release: waits for the three release assets, installs into a throwaway root with the ROCm SDK, verifies it, then under one short GPU lease per layout starts flashnext-4gpu and qwen27b-tp3-q8, runs the canary and stops cleanly; prints one result line in the evidence table's columns and deletes its temp directory and install root. |
| `tools/lab/radiance/unit_harness.py` | **KEEP** | Unit harness (RCS25): builds one libr4d unit family for gfx1100 or gfx1201 into a small test plugin in about 80 s and checks it against an installed release: compiled resource records kernel by kernel, output hashes of the family's selftest case over its trunk shapes and row counts, and a cold ABBA replay of the configured rows in bounded windows until the fastest two agree; the card stages run under the gpu lease. RCS26/27 adds offline group/overlay route planning and explicit nonpass for missing evidence. |
| `tools/lab/radiance/legacy_lane_bench.hip` | **TRANSITIONAL** | RUM19 H06/H07 measurement-only W4H2, OutputLane and Quad16 gate/up and DOWN launch skeletons; H13a adds fixed M1/E512/TK10 W4H2 GU execution, guards and bounded timing. Delete at H5 with legacy executor; preserve recipes and final evidence. |
| `tools/lab/radiance/legacy_lane_bench_contract.h` | **TRANSITIONAL** | RUM19 H06/H07 host geometry/describe/refusal and H13a fixed-cell wire/guard contract for legacy measurement adapter. Delete at H5 with legacy executor. |
| `tools/lab/radiance/legacy_lane_h13a.md` | **TRANSITIONAL** | KAB03 fixed-cell wire format, source rules, offline oracle and unverified card qualification checklist. Retain with the H13a adapter until H5 retirement; preserve final evidence. |
| `tools/lab/radiance/w4_decode_cell.py` | **TRANSITIONAL** | H13a host fixed-cell H04 operand generator and independent E4M3/INT8 BF16-boundary oracle; NumPy, no production imports or device access. Delete at H5 with legacy adapter; retain evidence and recipes. |
| `tools/lab/radiance/h08_lane_oracle.h` | **TRANSITIONAL** | RUM19 H08 header-only C++17 scalar host reference of the legacy lane quant + reduce chain (OutputLane W4 form: route front end, gate/up and down GEMMs, gated quant, token reduce, helper combine); no HIP, worker, server or radiance headers. Delete at H5 with the legacy executor it characterizes. |
| `tools/lab/radiance/h08_lane_oracle_test.cpp` | **TRANSITIONAL** | RUM19 H08 CPU test of the oracle: conversions against independent models (double RNE, `_Float16`, Sylvester Hadamard), miniature dropped/weighted/mixed-width case, the 65520 combine threshold and independently compiled behavioral mutations. Delete at H5 with the legacy executor it characterizes. |
| `tools/lab/radiance/h08-lane-oracle.sh` | **TRANSITIONAL** | RUM19 H08 CPU-only build/run wrapper; explicit output directory, masked devices and warnings-as-errors build. Delete at H5 with the legacy executor it characterizes. |
| `tools/lab/radiance/w4-decode-check.cpp` | **TRANSITIONAL** | Radiance RUM19 Slice 1 synthetic CPU W4NL64/E4M3 oracle and mutation checker; no production imports, row registration or device qualification. |
| `tools/lab/radiance/w4-decode-check.sh` | **TRANSITIONAL** | Radiance RUM19 Slice 1 CPU-only build/run wrapper; explicit output directory, masked devices and warnings-as-errors build. |
| `tools/lab/radiance/w4nl64-hostref.cpp` | **TRANSITIONAL** | Radiance RUM19 H05 scalar host reference and layout adapter for the W4NL64 (w4nl64a8h) packed-fp16 decode form: mirrors lane_moe_gemv_w4h2's kernel order (TK04 E4M3->f16 staging, 16-entry codebook, per-64 E4M3 weight scales times 2^-13, per-128 f32 activation scales, fdot2 groups, lane fold, one bf16 narrow) with file:line, judged against an independent double-precision oracle reading the canonical codes and hand values; no production imports, no card. |
| `tools/lab/radiance/w4nl64-hostref.sh` | **TRANSITIONAL** | Radiance RUM19 H05 CPU-only build/run wrapper; explicit output directory, masked devices and warnings-as-errors build. |
| `tools/lab/radiance/CMakeLists.txt` | **TRANSITIONAL** | Opt-in legacy-lane-bench lab build, excluded from default builds, runtime bundle and release archives. Delete at H5 with legacy adapter. |
| `tools/lab/radiance/ggml-row-check.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RUM22 S1: checks libr3's IQ2_XXS `moe_gemm_ggml` expert row and `router_scored_topk` row on a gfx1100 card through the plugin ABI, against libref's definition with bounds derived per element (card-free `--rows-only`, `--selftest` and `--fake` modes). |
| `tools/lab/radiance/ggml-row-check.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for ggml-row-check: builds it against a lane build's ABI, runs the card-free stages, then two processes on one XTX under a short per-card lease and compares their output hashes. |
| `tools/lab/radiance/scheduler_burst.cpp` | **KEEP** | Host-only burst workload fixture (VTP59/60): includes upstream `sched_test.cpp` and drives the real Radiance scheduler with its fakes; no GPU, no second scheduler. |
| `tools/lab/radiance/scheduler_burst.py` | **KEEP** | Builds and runs the burst fixture against the composed host sources and reports per-scenario step, row and emission counts (VTP59/60 fast scheduler screen). |
| `tools/lab/radiance/scheduler_defaults.cpp` | **KEEP** | Host test of the composed bring-up block's effective scheduler defaults with only the architecture probe faked; included by upstream `config_test.cpp` (default-drift gate). |
| `tools/lab/radiance/scheduler_sim.py` | **KEEP** | Small test-only extension of the native burst simulator for synchronous bursts; exact anchors fail closed on upstream change; native simulated time for emission metrics. |
| `tools/lab/radiance/scheduler_screen.py` | **KEEP** | Deterministic orchestration of the burst screen with frozen cost hypotheses; ranks Pareto trade-offs for review, never selects a production setting. |
| `tools/lab/radiance/unit_stubs.py` | **KEEP** | The harness's stub generator: the exports of the units a harness plugin leaves out, returning RAD_E_UNSUPPORTED, so the selftest can load it. |
| `tools/lab/radiance/unit_families.toml` | **KEEP** | The harness's families: units, support units, hash matrix and replay matrix per family. |
| `tools/lab/radiance/unit_stress.py` | **KEEP** | The harness's stress mode (RSC30): runs built family selftests on one leased card for a bounded time, steady or as a one-process-per-family hammer, compares every output fingerprint with the first and with a stock-power reference, gates the run on measured board power and records read-only telemetry; never writes a power setting. Its controls did not flag the known-bad R9700 setting, so a clean result proves nothing alone (docs/evidence/2026-12-02-rsc30-reply-stability). |
| `tools/lab/radiance/unit_burst.py` | **KEEP** | The stress mode's burst controller (RSC30): duty-cycle and period pacing, the one-step coverage fixtures and link copies, and the per-fixture first-mismatch record. |
| `tools/lab/radiance/unit_burst.inc` | **KEEP** | The burst fixtures injected into the harness's copy of the selftest source (never into upstream source). |
| `tools/lab/radiance/unit_hammer.inc` | **KEEP** | The hammer loop injected into the harness's copy of the selftest source: back-to-back launches with a periodic output hash. |
| `tools/lab/radiance/UNIT_BURST.md` | **KEEP** | Notes for the burst mode: what each fixture covers, its limits and the card-run plan. |
| `tools/lab/radiance/arm_yaml.py` | **KEEP** | Writes one lab arm of a serving config: a copy of a native YAML with targeted text edits at named YAML paths (no `--set` on a managed start); every other byte of the base file is unchanged. Used by `flashnext-parity.sh`. |
| `tools/lab/radiance/native-arms/helper-kld/helper-off.yaml` | **KEEP** | Native YAML arm generated by `native_arms.py` from `native-arms.json`. |
| `tools/lab/radiance/native-arms/helper-kld/helper-on.yaml` | **KEEP** | Native YAML arm generated by `native_arms.py` from `native-arms.json`. |
| `tools/lab/radiance/native-arms/helper-combine-kld/combine0.yaml` | **KEEP** | Native YAML arm generated by `native_arms.py` from `native-arms.json`. |
| `tools/lab/radiance/native-arms/helper-combine-kld/combine1.yaml` | **KEEP** | Native YAML arm generated by `native_arms.py` from `native-arms.json`. |
| `tools/lab/radiance/CANDIDATE_RECALL.md` | **KEEP** | ENG14 capture and analysis procedure. |
| `tools/lab/radiance/candidate_recall.py` | **KEEP** | ENG14 offline tree-gain estimate from a candidate capture. |
| `tools/lab/radiance/candidate_recall_serving_run.py` | **KEEP** | ENG14 serving run that produces the capture. |
| `tools/lab/radiance/test_candidate_recall.py` | **KEEP** | Card-free tests for the ENG14 analyser. |
| `tools/lab/radiance/native-arms/helper-kld/reference.yaml` | **KEEP** | Hand-authored native YAML the `helper-kld.json` job records its KL reference from (two-XTX, tp 2 exact wire, no helper). |
| `tools/lab/radiance/native-arms/27b-native-kld/reference.yaml` | **KEEP** | Native YAML the `27b-native-kld.json` job records its KL reference from (qwen27b-tp3-q8, native kernels off); generated from `native-arms.json`. |
| `tools/lab/radiance/native_arms.py` | **KEEP** | Writes or checks (`--check`) every native lab arm YAML under `native-arms/` from the recipes in `native-arms.json`, through `arm_yaml.py`. |
| `tools/lab/radiance/native-arms.json` | **KEEP** | Recipe (base config plus `arm_yaml.py` sets) of each native lab arm YAML used by the KLD jobs. |
| `tools/lab/radiance/needle_probe.py` | **KEEP** | MRC06 native-owner-scoped needle retrieval; full corpus and result are MRC01 blobs, --out is digest-only. |
| `tools/lab/radiance/flashnext_parity.py` | **KEEP** | Flash-Next raw metric parser and immutable run-record publisher. Baselines and comparisons use `bigcherry results`; no parity summary writer or reader remains. CPU fixture: `tools/tests/lab/test_flashnext_parity.py`. |
| `tools/lab/radiance/host-link-bw.hip` | **TRANSITIONAL** | `radiance` lab topic file; one card's host-link bandwidth as the remote-MoE path uses it (kernel reads/writes of pinned mapped host memory, and hipMemcpy), 21 MiB = two result planes of a 2048-row step (RAD23). Build: hipcc -O3 --offload-arch=gfx1030,gfx1100,gfx1201. |
| `tools/lab/radiance/host-link-duplex.hip` | **TRANSITIONAL** | `radiance` lab topic file; HL01: one card's host link in both directions at once (kernel and copy-engine pull/push, serial vs duplex) and beside a compute-bound kernel, to decide whether tail transfers can overlap its GEMM. Build: hipcc -O3 --offload-arch=gfx1030,gfx1100,gfx1201. |
| `tools/lab/radiance/hl02-host-attributes/analyse_matrix.py` | **TRANSITIONAL** | HL02 strict offline normalization and matched-group/error gates for GPU-mapped-host contention and serial CPU-push evidence. |
| `tools/lab/radiance/hl02-host-attributes/host_attributes.hip` | **TRANSITIONAL** | HL02 isolated HIP benchmark of GPU mapped-host reads/writes by host allocation attribute; emits full-word verified primary-read/write contention rates. |
| `tools/lab/radiance/hl02-host-attributes/run_matrix.py` | **TRANSITIONAL** | HL02 exclusive-lease experiment orchestrator for bounded paired coherent/non-coherent/write-combined victim and primary-read/write controls. |
| `tools/lab/radiance/hl02-host-attributes/threeway_push.hip` | **TRANSITIONAL** | HL02 Gate B lease-gated HIP harness: concurrent CPU BAR push (DMA-BUF, non-temporal stores) versus GPU pull to every card at all-reduce sizes, with device-time-bounded GPU producers, a CPU three-partial BF16 sum and full-word GPU verification. |
| `tools/lab/radiance/hl02-host-attributes/run_threeway.sh` | **TRANSITIONAL** | HL02 Gate B runner: three threeway_push sessions (forward, reverse, forward), to be run under the exclusive gpu lease. |
| `tools/lab/radiance/hl02-host-attributes/analyse_threeway.py` | **TRANSITIONAL** | HL02 Gate B offline analyser: rejects incomplete or unverified sessions, excludes serialized producer-arm transfers, reports per-arm/size p50/p95 makespan and per-card rate. |
| `tools/lab/radiance/hl02-host-attributes/run_push_control.py` | **TRANSITIONAL** | HL02 bound serial RAD50 DMA-BUF CPU-push versus GPU-pull comparator under primary read/write/idle controls; no production transport. |
| `tools/lab/radiance/hl02-host-attributes/run_live_repeats.py` | **TRANSITIONAL** | HL02 repeated independent RAD50 pre-armed GPU-live DMA-BUF/full-word verification on selected receivers, with strict generation checks. |
| `tools/lab/radiance/hl02-host-attributes/run_live_under_read.py` | **TRANSITIONAL** | HL02 bound owned-child first-PEG GPU reader while RAD50 pre-armed live receive is verified per affected GPU; not simultaneous three-way transport. |
| `tools/lab/radiance/decode_logprobs.py` | **TRANSITIONAL** | `radiance` lab topic file; decode-path quality of two arms from greedy top-20 logprobs: shared-prefix KL, top-1 agreement, margin at the first divergence (RAD15). |
| `tools/lab/radiance/decode-logprobs-run.sh` | **TRANSITIONAL** | `radiance` lab topic file; serves a model with a setting off then on and runs decode_logprobs.py (RAD15). |
| `tools/lab/radiance/hc-down-fp8-validate.hip` | **TRANSITIONAL** | `radiance` lab topic file; standalone correctness validation of an FP8 WMMA hc_read down-product kernel (rocwmma::fragment) before any radiance patch (RAD15). |
| `tools/lab/radiance/hc-down-fp8-isolate.hip` | **TRANSITIONAL** | `radiance` lab topic file; isolates whether rocwmma's fragment API handles a large matrix stride correctly, independent of the full validation harness (RAD15). |
| `tools/lab/radiance/ndump-quant-check.hip` | **TRANSITIONAL** | `radiance` lab topic file; real E4M3 round-trip error on ground-truth hc_read activation data (RAD15). |
| `tools/lab/radiance/rdna2-draft-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD16 step 1, projects the MTP drafter's GEMM cost on the 6900 XT (gfx1030). |
| `tools/lab/radiance/hc-wdump-libr4d-patch.py` | **TRANSITIONAL** | `radiance` lab topic file; patches a scratch libr4d copy to dump the real W_down operand, confirming the on-disk row stride against a live container (RAD17). |
| `tools/lab/radiance/hc-pf2-quant-a8.hip` | **TRANSITIONAL** | `radiance` lab topic file; validates the GPT-designed wave-per-128-group FP8 activation quantisation pre-pass against real ground truth (RAD17). |
| `tools/lab/radiance/hc-down-fp8-real-layout.hip` | **TRANSITIONAL** | `radiance` lab topic file; validates the FP8 WMMA down-product against hc_read's real packed weight layout (codes+scales per row), on real activation and weight bytes together (RAD17). |
| `tools/lab/radiance/hc-down-fp8-fullscale.hip` | **TRANSITIONAL** | `radiance` lab topic file; validates the completed FP8 down-product epilogue at the real RT=64/lr=320/8-wave scale, real activation and weight bytes (RAD17). |
| `tools/lab/radiance/hc-down-fp8-regmap.hip` | **TRANSITIONAL** | `radiance` lab topic file; empirically derives and cross-checks rocwmma's accumulator fragment per-thread operator[] register layout against store_matrix_sync's documented output, enabling the FP8 down kernel to skip the LDS round-trip (RAD17). |
| `tools/lab/radiance/hc-upmix-gemm-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; benchmarks a tuned hipBLASLt BF16 GEMM at hc_up_mix_wide_kernel's real shape (M=2048, K=320, N=10240) to find out whether the shared BF16 up/mix kernel has real headroom before chasing more FP8-path optimisation (RAD17). |
| `tools/lab/radiance/hc-upmix-epilogue-diag.hip` | **TRANSITIONAL** | `radiance` lab topic file; diagnostic hipBLASLt GEMM + separate HIP epilogue kernel reproducing hc_up_mix_wide_kernel's mixing formula, measuring full combined latency and numerical correctness against the production fused kernel's 261us (RAD17). |
| `tools/lab/radiance/hc-pf2-quant-reduce.hip` | **TRANSITIONAL** | `radiance` lab topic file; isolated test of the cross-thread amax reduction hc_down_pf2_kernel's real FP8 down-product needs, validated against real ground-truth data (RAD15). |
| `tools/lab/radiance/hc-down-fp8-e2e.hip` | **TRANSITIONAL** | `radiance` lab topic file; end-to-end combination of the proven cross-thread quantiser and the proven WMMA down-product kernel on real ground-truth activation data (RAD15). |
| `tools/lab/radiance/run-radiance.sh` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/27b-native-kld.json` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/27b-native-kld/compat.yaml` | **TRANSITIONAL** | native YAML arm of `27b-native-kld.json`, written by `arm_yaml.py` (test_native_kld_job checks it); experiment-only, disposed with that job. |
| `tools/lab/radiance/27b-native-kld/attn-native.yaml` | **TRANSITIONAL** | native YAML arm of `27b-native-kld.json`, written by `arm_yaml.py` (test_native_kld_job checks it); experiment-only, disposed with that job. |
| `tools/lab/smoke-models/README.md` | **TRANSITIONAL** | `smoke-models` lab topic file (see `tools/lab/smoke-models/README.md`); produces the MEN24 CPU smoke models (former MEN15). |
| `tools/lab/smoke-models/fetch-tiny.sh` | **TRANSITIONAL** | `smoke-models` lab topic file (see `tools/lab/smoke-models/README.md`); produces the MEN24 CPU smoke models (former MEN15). |
| `tools/lab/radiance/wire-quality/README.md` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/wire-quality/codec_mock.py` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/fn-profile-compare.py` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); rocprofv3 kernel/copy trace and comparison, not covered by ab-benchmark (MEN11); kept. |
| `tools/lab/radiance/rum09_phase_timeline.py` | **TRANSITIONAL** | RUM09 native trace analyzer; aligns device events per rank to cold/warm windows, refuses invalid/missing events. |
| `tools/lab/radiance/fn-profile.sh` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); rocprofv3 kernel/copy trace attached by PID to the engine and helpers of a native `bc-serve serve` session, stopped with `bc-serve stop`; not covered by ab-benchmark (MEN11); kept. The manual helper launcher it used to wrap is deleted. |
| `tools/lab/radiance/gpu-mailbox/README.md` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, replaced by bigcherry commands under MEN11/MEN14. |
| `tools/lab/radiance/gpu-mailbox/mailbox_probe.cpp` | **TRANSITIONAL** | `radiance` lab topic file (see `tools/lab/radiance/README.md`); experiment-only, replaced by bigcherry commands under MEN11/MEN14. |
| `tools/lab/radiance/barrier-value-bench.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 stage A: cross-process AMD BARRIER_VALUE packet-processor waits (R9700 producer to XTX consumer), latency and correctness with no resident wait kernel or host polling. |
| `tools/lab/radiance/barrier-value-stage-a.sh` | **TRANSITIONAL** | `radiance` lab topic file; runner for barrier-value-bench: cross-process BARRIER_VALUE latency, then XTX idle power and GFX activity with 0/1/2/4/8 queues held at an unsatisfied barrier. |
| `tools/lab/radiance/event-fence-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 diagnosis: does a completion event recorded after every request slow the next request's weight-streaming kernels (GPU-clock timed). |
| `tools/lab/radiance/gpu-read-bw.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD23: plain 16-byte read bandwidth of one card at 64 MB to 1.2 GB, the floor against which a kernel's achieved GB/s is read (R9700: 616-639 GB/s). |
| `tools/lab/radiance/heat-placement/heat-invert.py` | **TRANSITIONAL** | RHP08/RSC35 offline recorded-route ranking; legacy hot-first max-count and optional validated cold-first for native ascending helper selection. Not an owner or launch authority. |
| `tools/lab/radiance/heat-placement/heat-drift.py` | **TRANSITIONAL** | `radiance` lab topic file; RHP05 stage A check: the share of live routes (a --record-heat histogram) that the active heat file sends to the heads and the tail against a re-ranked file; exits 3 and writes the re-ranked hot-first file when the tail takes more than --ratio x its re-ranked share (RAD23: matched heat ~1.5%, mismatched 4-12%). Restart with --heat to activate. |
| `tools/lab/radiance/heat-placement/heat-watch.py` | **TRANSITIONAL** | `radiance` lab topic file; RHP05 stage A, recommend-only: beside a server started with --record-heat it judges the last --window seconds of live routes with heat-drift.py every --every seconds and, when a re-rank is advised, writes the re-ranked hot-first file and prints the restart command (never restarts itself). |
| `tools/lab/radiance/heat-placement/rhp01-evidence-off.json` | **TRANSITIONAL** | `radiance` lab topic file; RHP01 diagnostics-off experiment input for the coverage runner. |
| `tools/lab/radiance/heat-placement/rhp01-evidence-on.json` | **TRANSITIONAL** | `radiance` lab topic file; RHP01 diagnostics-on experiment input for the coverage runner. |
| `tools/lab/radiance/ltx-tp3/README.md` | **TRANSITIONAL** | LTX-2.5 TP3 native card-free reference and mock-test evidence only; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/CMakeLists.txt` | **TRANSITIONAL** | LTX-2.5 TP3 native card-free reference and mock-test evidence only; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_reference.h` | **TRANSITIONAL** | LTX-2.5 TP3 native card-free reference and mock-test evidence only; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_reference_test.cpp` | **TRANSITIONAL** | LTX-2.5 TP3 native card-free reference and mock-test evidence only; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_protocol.h` | **TRANSITIONAL** | LTX-2.5 TP3 card-free schedule, leader and stale-conditioning mock; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_protocol_test.cpp` | **TRANSITIONAL** | LTX-2.5 TP3 card-free schedule, leader and stale-conditioning mock; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_numerical_test.cpp` | **TRANSITIONAL** | Card-free LTX self/cross-attention dense-vs-TP3 numerical test; see docs/design/ltx25-iq8r-tp3.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_linear_test.cpp` | **TRANSITIONAL** | Card-free LTX fused QKV/KV, gate and FFN/out shard arithmetic, with IQ8R K-boundary refusals; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_rms_test.cpp` | **TRANSITIONAL** | Card-free multirow all-head Q/K RMS and input-validation reference; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_handoff_test.cpp` | **TRANSITIONAL** | Card-free optional gfx1030 text/connector ownership, sizing and replay-safe mailbox reference; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_guidance_test.cpp` | **TRANSITIONAL** | Card-free guided-pass/stage-28 rank order, pass epoch/branch mismatch and negative control; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_output_test.cpp` | **TRANSITIONAL** | Card-free decoder/first-frame/upscale leader-only and cancellation ownership reference; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_micro_pipeline_test.cpp` | **TRANSITIONAL** | Card-free synthetic LT3 component-chain contract, not engine E2E; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_i8a8h_test.cpp` | **TRANSITIONAL** | Card-free source-derived H128/i8 nearest-even IQ8R activation quantization and legal TP3 K-shard invariance; see docs/design/ltx25-tp3-component-test-ladder.md. |
| `tools/lab/radiance/ltx-tp3/ltx_tp3_builder_shard_test.cpp` | **TRANSITIONAL** | Diagnostic C01 builder admission test, compiles the actual opt-in Radiance patch header. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/CMakeLists.txt` | **TRANSITIONAL** | Isolated LTX C01 source compile and optional ABI-matched real RadBuilder read-only model declaration gate, not production. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_c01_weight_receipt_test.cpp` | **TRANSITIONAL** | Native 2.2 RadBuilder IQ8R weight-view/span receipts across DiT blocks; not full graph or GPU parity. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_c02_lin_declare_test.cpp` | **TRANSITIONAL** | Opt-in test including real patched LTX `Lin::declare` and 2.2 native Builder/host registry; C02-C06 native source-backed weight, reduce, global Q/K RMS and 576 complete self-attention host graph checks. No GPU execution or payload loading. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_c05_issued_test.cpp` | **TRANSITIONAL** | LTX02 shared-source C05 Q/K native RadCtx host/AQL graph issue on three ranks, using real checkpoint gains and an exact BF16 seeded-activation oracle; not full-model parity or production. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_native_aql_roster.h` | **TRANSITIONAL** | One shared three-device native AQL admission/registry test helper for the existing C05 issued graph and C06 instance probe; no runtime device policy, collective or new loader. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_pass_residency.h` | **TRANSITIONAL** | Opt-in lab probe: loads every DiT weight plane and the declared activation arena on one card to measure full-DiT residency for a latent geometry; no runtime placement policy. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_pass_full.h` | **TRANSITIONAL** | Opt-in lab prototype: four independent full-DiT guidance passes on separate cards with same-card bit-equality and cross-card error reporting; no production scheduling. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_pass_uneven.h` | **TRANSITIONAL** | Opt-in lab prototype: splits a guidance pass by native block range across cards with a pinned-host hand-off, to measure uneven placement against the 2/1/1 layout; no production scheduling. |
| `tools/lab/radiance/ltx-tp3/native-c01-gate/generate_pass_range.py` | **TRANSITIONAL** | Configure-time generator for the opt-in uneven-placement lab: extracts the pinned LTX2 DiT evaluation into a block-range variant without modifying engine source. |
| `tools/lab/radiance/native-mixed-ar/CMakeLists.txt` | **TRANSITIONAL** | RUM13 one native Radiance AQL/ABI44 mixed-card collective build; direct-HIP target deleted; no production serving integration. |
| `tools/lab/radiance/native-mixed-ar/mixed_ar_test.cpp` | **TRANSITIONAL** | RUM13 AQL-only native cross-DSO collective and duplicate-GPU prelaunch refusal; 33/33 exact BF16 per variant passes on gfx1100/gfx1100/gfx1201 with exact video/audio BF16 output checks. |
| `tools/lab/radiance/native-mixed-ar/run_mixed_ar.py` | **TRANSITIONAL** | RUM13 opt-in lease-gated native AQL GPU runner with per-device/row JSON/log receipts; not CI or production serving. |
| `tools/tests/lab/test_ltx_iq8r_shards.py` | **TRANSITIONAL** | C01 optional read-only real-RAD2 raw-plane sharding, fused-bank and bias contract test; CPU only, not native loader/GPU parity. |
| `tools/lab/radiance/hostread-idle-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 diagnosis: does a kernel reading host-mapped memory slow down when the host CPU is idle versus busy-looping. |
| `tools/lab/radiance/idle-gap-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 diagnosis: VRAM-streaming kernel with an idle gap, host waiting by event polling vs blocking-sync event. |
| `tools/lab/radiance/ipc-signal-bench.cpp` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 experiment B: can a helper process sleep in the driver (blocked HSA signal wait) until another process's GPU work completes. |
| `tools/lab/radiance/kernel-gfx11-mes-fix.py` | **TRANSITIONAL** | `radiance` lab topic file; RAD20 backport of the gfx11 MES oversubscription-timer fix to a Linux v7.0.13 kernel tree. |
| `tools/lab/radiance/wait-interference-bench.hip` | **TRANSITIONAL** | `radiance` lab topic file; RAD20: does a wait armed on an idle second stream slow kernels on the active stream (idle, hipStreamWaitValue32, own one-wave wait kernel). |
| `tools/lab/rccl/ar-latency.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/ar-latency.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/bidir-check.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/bidir-check.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/both-ar.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/build-rccl-nohostcall.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/cpu-root-ar.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/cpu-root-ar.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/h2d-check.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/large-host-ar.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/large-host-ar.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/p2p-check.hip` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/queue-ar-latency.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/queue-rccl-env-sweep.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/queue-rccl-nohostcall.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/rccl/rccl-env-sweep.sh` | **TRANSITIONAL** | `rccl` lab topic file (see `tools/lab/rccl/README.md`); experiment-only, disposed per that README. |
| `tools/lab/reference-vllm/bench-openai.py` | **TRANSITIONAL** | `reference-vllm` lab topic file (see `tools/lab/reference-vllm/README.md`); experiment-only, disposed per that README. |
| `tools/lab/reference-vllm/run-llamacpp-r9700.sh` | **TRANSITIONAL** | `reference-vllm` lab topic file (see `tools/lab/reference-vllm/README.md`); experiment-only, disposed per that README. |
| `tools/lab/reference-vllm/run-radiance.sh` | **TRANSITIONAL** | `reference-vllm` lab topic file (see `tools/lab/reference-vllm/README.md`); experiment-only, disposed per that README. |
| `tools/lab/results/harvest.sh` | **TRANSITIONAL** | `results` lab topic file (see `tools/lab/results/README.md`); experiment-only, disposed per that README. |
| `tools/lab/results/summarize.py` | **TRANSITIONAL** | `results` lab topic file (see `tools/lab/results/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/mock_pipeline.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/mock_series_binding.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/real_bigcherry_process_smoke.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/real_bundle_failure_smoke.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/real_recovery_smoke.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/service_recovery_smoke.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/slurm_noble_smoke.sh` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/slurm_noble_v1_smoke.sh` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/slurm_noble_v2_smoke.sh` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/slurm_noble_v3_smoke.sh` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/run-campaign-durability/tree_activity_race_smoke.py` | **TRANSITIONAL** | `run-campaign-durability` lab topic file (see `tools/lab/run-campaign-durability/README.md`); experiment-only, disposed per that README. |
| `tools/lab/stagger-harness/llama_prefill_harness.cpp` | **TRANSITIONAL** | `stagger-harness` lab topic file (see `tools/lab/stagger-harness/README.md`); experiment-only, disposed per that README. |
| `tools/lab/stagger-harness/meta_pair_harness.cpp` | **TRANSITIONAL** | `stagger-harness` lab topic file (see `tools/lab/stagger-harness/README.md`); experiment-only, disposed per that README. |
| `tools/lab/stagger-harness/run-llama.sh` | **TRANSITIONAL** | `stagger-harness` lab topic file (see `tools/lab/stagger-harness/README.md`); experiment-only, disposed per that README. |
| `tools/lab/stagger-harness/run.sh` | **TRANSITIONAL** | `stagger-harness` lab topic file (see `tools/lab/stagger-harness/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-build.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-rocm-shim.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-routing.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-smoke.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-swift-bench.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-swift.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/bcop37-system.sh` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/iq_pack-ud.diff` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/routing-balance.py` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/strata/routing-skew.py` | **TRANSITIONAL** | `strata` lab topic file (see `tools/lab/strata/README.md`); experiment-only, disposed per that README. |
| `tools/lab/vulkan/probe-27b-vk.sh` | **TRANSITIONAL** | `vulkan` lab topic file (see `tools/lab/vulkan/README.md`); experiment-only, disposed per that README. |
| `tools/lab/vulkan/queue-vk-ar.sh` | **TRANSITIONAL** | `vulkan` lab topic file (see `tools/lab/vulkan/README.md`); experiment-only, disposed per that README. |
| `tools/lab/vulkan/queue-vk-first.sh` | **TRANSITIONAL** | `vulkan` lab topic file (see `tools/lab/vulkan/README.md`); experiment-only, disposed per that README. |
| `tools/lab/radiance/xtx27-PROGRESS.md` | **TRANSITIONAL** | XDP01-02 dual-XTX prefill and KV-budget lab progress ledger; experiment-only. |
| `tools/lab/radiance/rhp20/tail.experiment.json` | **TRANSITIONAL** | RHP20 two-XTX plus RDNA2 tail forced-churn experiment; lab-only. |
| `tools/lab/radiance/rhp20/tail-combine.experiment.json` | **TRANSITIONAL** | RHP20 RDNA2 tail with CPU combine forced-churn experiment; lab-only. |
| `tools/lab/radiance/xtx27_kv_budget.py` | **TRANSITIONAL** | XDP02 card-free long-context KV and dual-XTX memory budget estimator; lab-only. |
| `tools/lab/radiance/xtx27_prefill.py` | **TRANSITIONAL** | XDP01 dual-XTX prefill measurement and fixture harness; lab-only. |
| `tools/lab/radiance/xtx27_quant_plan.py` | **TRANSITIONAL** | XDP03 card-free quantization/precision budget and risk planner; experiment-only. |
| `tools/lab/radiance/xtx27_quant_select.py` | **TRANSITIONAL** | XDP03 fail-closed mixed-precision candidate selector and evidence gate; experiment-only. |
| `tools/lab/radiance/iq6r_v4_adaptive.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): adaptive checkpoint conversion, run only after micro controller handoff; experiment-only. |
| `tools/lab/radiance/iq6r_v4_adaptive_controller.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): fail-closed adaptive IQ6R controller; experiment-only. |
| `tools/lab/radiance/iq6r_v4_adaptive_handoff.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): controlled handoff from a live micro stage to adaptive checkpoints; experiment-only. |
| `tools/lab/radiance/iq6r_v4_audit_artifact.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): card-free, fail-closed post-conversion RAD2 artifact structure audit; experiment-only. |
| `tools/lab/radiance/iq6r_v4_controller.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): detached, fail-closed controller for staged conversion; experiment-only. |
| `tools/lab/radiance/iq6r_v4_convert_experimental.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): release-locked conversion, runs only within an exclusive GPU lease; experiment-only. |
| `tools/lab/radiance/iq6r_v4_crash_probe.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): isolated GPTQ SIGSEGV reproducer with gdb backtrace capture; experiment-only. |
| `tools/lab/radiance/iq6r_v4_fetch_hessians.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): fetch and checksum the pinned public 27B calibration Hessians; experiment-only. |
| `tools/lab/radiance/iq6r_v4_head_view.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): read-only classified checkpoint view with the original DFlash2 source head; experiment-only. |
| `tools/lab/radiance/iq6r_v4_micro_controller.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): fail-closed controller for one-tensor micro-checkpoints; experiment-only. |
| `tools/lab/radiance/iq6r_v4_micro_convert.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): single-GPTQ-tensor, independently sealed conversion, one stage per invocation; experiment-only. |
| `tools/lab/radiance/iq6r_v4_offline.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): card-free source/recipe/calibration inventory; experiment-only. |
| `tools/lab/radiance/iq6r_v4_offload.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): validates device code images before a GPU-assisted conversion; experiment-only. |
| `tools/lab/radiance/iq6r_v4_prepare_grams.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): converts pinned upper-triangle Hessian safetensors to RADGRAM2; experiment-only. |
| `tools/lab/radiance/iq6r_v4_prepare_quality.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): card-free audit of the pinned held-out reference corpus and golden layout; experiment-only. |
| `tools/lab/radiance/iq6r_v4_rdna3_preflight.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): offline gfx1100 IQR code-image and exported-hook admission preflight; experiment-only. |
| `tools/lab/radiance/iq6r_v4_rdna3_registry.cpp` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): RDNA3 registry reference that never opens the plugin runtime; experiment-only. |
| `tools/lab/radiance/iq6r_v4_stage_recipes.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): cumulative runnable stage recipes on the pinned W8A8 trunk; experiment-only. |
| `tools/lab/radiance/iq6r_v4_staged_convert.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): resumable, stage-sealed full-model conversion on managed gfx1201; experiment-only. |
| `tools/lab/radiance/iq6r_v4_validate_hessians.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): validates all 257 public RADGRAM2 Hessians before conversion; experiment-only. |
| `tools/lab/radiance/iq6r_v4_verify_grams.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): card-free sample audit of converted Grams against source Hessians; experiment-only. |
| `tools/lab/radiance/hip_wrong_arch/launch_probe.hip` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): HIP launch probe that must error, not SIGSEGV, on a wrong-architecture build; experiment-only. |
| `tools/lab/radiance/hip_wrong_arch/run_matrix.py` | **TRANSITIONAL** | IQ6R-V4 lane (XDP10/XDP11): isolated ROCm HIP wrong-architecture A/B under an exclusive GPU lease; experiment-only. |
| `tools/lab/radiance/recall.py` | **TRANSITIONAL** | `radiance` lab topic file; long-context needle recall check against a served model (completion style, three depths, calibrated prompt sizes, resumable JSON lines); offline selftest. |
| `tools/lab/radiance/recall2.py` | **TRANSITIONAL** | `radiance` lab topic file; long-context recall v2 (chat endpoint, thinking on, decoys, a not-in-text control, a small-size gate before large sizes); imports recall.py; offline selftest. |
| `tools/lab/radiance/lab-window.sh` | **TRANSITIONAL** | `radiance` lab topic file; one lab serving window: checked stop, optional install and Gate E, optional card command, restart with /health wait; never deletes the previous run directory. |
| `tools/tests/lab/test_recall_tool.py` | **TRANSITIONAL** | Card-free tests of recall.py and recall2.py (their selftests against an in-process fake server). |
| `tools/tests/lab/test_lab_window.py` | **TRANSITIONAL** | Card-free tests of lab-window.sh against fake bc-serve/bc-release/agent-lease programs. |
| `tools/lab/rad42-bar-push/chunk_contract.py` | **TRANSITIONAL** | RAD42 CPU-only chunk-contract model and replay fixture; lab-only. |
| `tools/lab/rad42-bar-push/critical_path_model.py` | **TRANSITIONAL** | RAD42 CPU-only stage/critical-path timing model; lab-only. |
| `tools/lab/rad42-bar-push/test_chunk_contract.py` | **TRANSITIONAL** | RAD42 card-free chunk-contract regression checks; lab-only. |
| `tools/lab/rad42-bar-push/test_chunk_stress.py` | **TRANSITIONAL** | RAD42 card-free chunk stress and adversarial fixtures; lab-only. |
| `tools/lab/rad42-bar-push/test_critical_path_model.py` | **TRANSITIONAL** | RAD42 card-free critical-path timing model tests; lab-only. |
| `tools/residency_gates.py` | **MOVE** | HI34 plan-specific gate moved to non-package `tools/lab/hi34-residency-gates/`; root wrapper retained for tests/legacy CLI. |
| `tools/rocm-env.ps1` | **MOVE** | Environment bootstrap; canonical destination tools/env/ in TR05. |
| `tools/rocm-env.sh` | **MOVE** | Environment bootstrap; canonical destination tools/env/ in TR05. |
| `tools/verify_slice_a.py` | **MOVE** | HI24 plan-specific verifier moved to non-package `tools/lab/hi24-slice-a/`; root wrapper retained for tests/legacy CLI. |

| `tools/bigcherry/bench/radiance_lab_records.py` | **KEEP** | Platform MRC06 adapter for native C++ calibration receipts, needle/image and leased RSC02 evidence; never imported into the C++ serving runtime. |

| `tools/lab/radiance/qwen4-multigpu/check_whole_expert.py` | **TRANSITIONAL** | Card-free experiment declaration contract runner. |
| `tools/lab/radiance/qwen4-multigpu/whole_expert_contract.cpp` | **TRANSITIONAL** | Recording builder and native remote-map experiment contract. |
| `tools/lab/radiance/qwen4-multigpu/prepare_arms.py` | **TRANSITIONAL** | Qwen4 whole-expert matched lab configurations; offline preparation only, not a serving authority. |
| `tools/lab/radiance/qwen4-multigpu/layer_placement.py` | **TRANSITIONAL** | RSC35/RUM36 offline expert placement proxy; lab-only, not a latency or serving authority. |
| `tools/lab/radiance/qwen4-multigpu/route_capped_placement.py` | **TRANSITIONAL** | RSC35/RUM36 offline route-capped placement proxy; lab-only, not a latency or serving authority. |
| `tools/lab/radiance/qwen4-native-expert-contract/contract.cpp` | **TRANSITIONAL** | RSC35/RUM19 native host declaration and synthetic RAD selected-load diagnostic; retire or graduate into existing native qualification after real model cells pass. |
| `tools/lab/radiance/qwen4-native-expert-contract/run.py` | **TRANSITIONAL** | RSC35/RUM19 isolated lab driver reusing matched native F1C host archive and plugin; writes only scratch receipts, no production build or serving authority. |
| `tools/lab/radiance/route-completeness/README.md` | **TRANSITIONAL** | RUM31 parked route-completeness lab: what the parked check is, why and how to run it; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/run.sh` | **TRANSITIONAL** | RUM31 parked route-completeness lab: builds and runs the four host tests into a scratch directory; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/route_sidecar.h` | **TRANSITIONAL** | RUM31 parked route-completeness lab: expected-route host library; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/mailbox_route_expected.h` | **TRANSITIONAL** | RUM31 parked route-completeness lab: specification model of the expected-route set; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/route_sidecar_test.cpp` | **TRANSITIONAL** | RUM31 parked route-completeness lab: library host test; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/route_sidecar_evaluate_test.cpp` | **TRANSITIONAL** | RUM31 parked route-completeness lab: claim evaluator host test; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/f3_native_route_seam_test.cpp` | **TRANSITIONAL** | RUM31 parked route-completeness lab: completion seam host test; no production imports. Graduate or delete under RUM31. |
| `tools/lab/radiance/route-completeness/f3_route_expected_test.cpp` | **TRANSITIONAL** | RUM31 parked route-completeness lab: specification model host test; no production imports. Graduate or delete under RUM31. |

## Exit status

TR00 inventory is captured and both pre-existing test/check issues from the original baseline are now dispositioned: one resolved upstream (RD19/PA05), one fixed directly (subject-digest test fixture). No evidence was fabricated and no other actor's catalog decision was silently reversed.

## Change Log

- 2026-08-28T01:48:44.131940+00:00 (updated-by): Updated (no visible changes)

## Ledger-events

- chg_20260828_015352_published-the-active-docs-refe_7868
- 2026-08-28T01:53:52.318064+00:00 (updated-by): Updated: section:ledger-events
- chg_20260828_015434_aligned-active-planning-record_5360
- 2026-08-28T01:54:34.237199+00:00 (updated-by): Updated: section:ledger-events


## RSC02 S16: immutable archived scripts (historical disposition, not live tooling)

The ten scripts were archived by the owner at immutable `archive/lab-*`
tags before this deletion. Each archive tag's path and blob ID were checked
against the precise source file before removal. These historical rows are
**not** current-state TOOL_DISPOSITION paths: the current registry and its
TR14.DISPOSITION_STALE enforcement remain unchanged. The retirement PR is
DRAFT only; no S15 hardware equivalence is claimed.

| Archived path | Disposition | Immutable archive tag | Original blob |
| --- | --- | --- | --- |
| archived: tools/lab/radiance/burst-idle.sh | **ARCHIVED** | `archive/lab-burst-idle` | `e98d5a5a1d656cbdeac6a31ca76a9ebf7d25e881` |
| archived: tools/lab/radiance/burst-trace.sh | **ARCHIVED** | `archive/lab-burst-trace` | `077738a92102f278a0fc5eb92d1b3a6f73c9e5dd` |
| archived: tools/lab/radiance/flashnext-probe.sh | **ARCHIVED** | `archive/lab-flashnext-probe` | `31008346a18b0bd6f74bb38fa9dac7ce24b0fe13` |
| archived: tools/lab/radiance/pwr03-idle-diag.sh | **ARCHIVED** | `archive/lab-pwr03-idle-diag` | `9b3c10820054d13bc9299480e5f39eb81e68d07c` |
| archived: tools/lab/radiance/rad20-burst-profile.sh | **ARCHIVED** | `archive/lab-rad20-burst-profile` | `463943237e30bcef3c977dce9d5b5dae039510d5` |
| archived: tools/lab/radiance/rad20-profile.sh | **ARCHIVED** | `archive/lab-rad20-profile` | `19ffb865bea5889ddfb872ee9441cb4cfa1e9733` |
| archived: tools/lab/radiance/rad20-queue-probe.sh | **ARCHIVED** | `archive/lab-rad20-queue-probe` | `52f13f1033a9b87dee0508d3260465b4cfe54433` |
| archived: tools/lab/radiance/rad20-helper-kill.sh | **ARCHIVED** | `archive/lab-rad20-helper-kill` | `2d9f9ededaed6c3730c0ed1cad5acfd5522753c9` |
| archived: tools/lab/radiance/rhp20-forced-move.py | **ARCHIVED** | `archive/lab-rhp20-forced-move` | `81a41aa8eaa7a0f6f731949d82676dc47fdae378` |
| archived: tools/lab/radiance/heat-placement/rhp01-coverage.sh | **ARCHIVED** | `archive/lab-rhp01-coverage` | `bd1b1e5b0084141850579d3df4ced32b653671f0` |