# RUM19 F0 and F1: identities, Runner consumer register, host-only native build

> **F0 lane/row register candidate (2026-12-03, independent review RV4953).**
> [Lane/row v2](preservation-register-lanes-v2.md) and the [companion A2 table](qbig-register-a2-corrections.md)
> are now prepared with [direct source verification and validation limits](register-v2-verification.md).
> This is a documentation candidate: the full masked core/lab gate has two existing recipe-arm failures;
> ready to ship: **no**. Matched W4 baseline freeze, device parity and H5 retirement remain open.

> **Corrections and later facts (2026-12-03), applied to the draft below.**
> - **Installed identity.** The table's `bc-radiance-2041.6.0` was true when this page was drafted (2026-12-02). The installed release is now **bc-radiance-2041.9.1** (archive `c9dd7c11`, Gate E PASS: flashnext 282 s, qwen27b-tp3-q8 22 s; see `../2026-12-03-rum19-card-windows/README.md`).
> - **F0 register.** The helper Runner register has **13 members**: `set_weight_format`, `prime_weight_layout`, `plan_weight`, `upload_weight`, `build_layer_table`, `set_rad46_sweep_variant`, `release_compare_lanes`, `set_shape`, `set_engine_world`, `start_upload`, `build_bank`, `drain_upload`, `lane_stats`.
> - **F1 final.** The F1 slice-1 test shipped as patch `rad0091_f1_native_routed_test` (PR #2075). Its receipt of record: libref is the strict bit-exact gate, libavx agreement is non-gating; **202 checks in 4 cases**, with the mutants and the all-NaN case failing as required. Older 240-check receipts (including the stage-1 report's) are earlier revisions.
> - **F2s.** The device spike ran 2,180 cells: 2,000 exact, 180 failures, all at M = 129 (output row 128). Page: `../2026-12-03-rum19-f2s-device-spike/README.md`; it ran libr3d, not the deployed libr3, and `qualifies_nothing=1`.
> - **F3 slice 1.** The count is **154 checks** (completion 23, delayed replay 71, cancellation 60), not 155; CTest 15/15 (3 new tests plus 12 existing CPU suites). F3 slice 1 is MERGED (#2083); only the later route-contract slice is unmerged, in a task worktree. Notes: `../2026-12-03-rum19-f3-wire-ownership-and-test-design/README.md`.
> - **Gate.** F0 baseline freeze and the delete/retain/replace decisions below stay a draft for review; a matched measured W4 baseline for 2041.x is still pending.

2026-12-02. GPU-free. Follows `../2026-12-02-helper-cardfree-first/README.md` (Next-agent handoff). Not a completed F gate: F0 baseline
freeze and the delete/retain/replace decisions below are a draft for review, and F1 has run only as far as stated.

## F0 identities (verified this session)

| Fact | Value | Source |
|---|---|---|
| Installed release | bc-radiance-2041.6.0, plan 2238f491, source slice 6e821a3b, installed and verified natively | install index and bundle record |
| Pinned upstream | fe12b49a610b6b7f57f747a84369441a258fabe3, version 2.4.1 | `engines/radiance/recipes.toml` |
| Composed ABI | RAD_ABI_VERSION 47 | composed tree `abi/rad_abi.h:22` |
| Source used for F1 | the production patch composition of current main, `patch-compose-check --compile none` (PASS, no gate failures) | scratch tree, not committed |
| Prior skeletons | Qwen35 IQ8R, Flash-Next HCBF16 W4, DeepSeek IQ2, 42.20 MiB in all, sparse, never weights | handoff page |

Still pending, not an offline pass: a matched measured W4 baseline for 2041.x (REL02's candidate used stock/policy-off four-GPU
Flash-Next and is not that). It is a leased A/B after F5. The R9700 setting for any later run is the qualified -75 mV, not the
-100 mV that changed replies (`../2026-12-02-rsc30-reply-stability/README.md`).

## F0 register: the helper Runner (`moe-remote/moe_remote_gpu.h`, 1,988 lines)

Callers are from `grep` over `engines/radiance/components` and `tools` (file:line, other than the definition).

| Runner member | Callers | Class |
|---|---|---|
| set_weight_format | r3_moe_worker.cpp:263 | REPLACE: the format switch (native MoeQ::format_of owns it) |
| prime_weight_layout | r3_moe_worker.cpp:306 | REPLACE: layout (native declared layouts) |
| plan_weight, upload_weight, build_layer_table | none outside the header | REPLACE: loader and layout, internal only |
| set_rad46_sweep_variant, release_compare_lanes | r3_moe_worker.cpp:370, :379 | DELETE: row-variant and comparison lanes (diagnostic) |
| set_shape | moe_lane_front.h:63, moe_lane_common.h:28, gemv_geometry_test.cpp:310 | retain the shape record, REPLACE its use by lanes |
| set_engine_world | worker_harness.h:265, r3_moe_worker.cpp:284 | RETAIN (topology) |
| start_upload, build_bank, drain_upload | worker_move_slots.h, moe_remote_epoch_test.cpp, forced_move_test.cpp, worker_policy_driver_test.cpp | RETAIN as the move-slot interface, REPLACE the upload bodies |
| lane_stats | worker_lanes.h:161 | RETAIN (statistics) |

Lane and row headers and who includes them:
- `moe_lane_gemm.h`: included by gemv_geometry.h, moe_lane_rows_stock_replay.h, moe_remote_gpu.h, gemv_geometry_test.cpp, `tools/lab/radiance/gfx1030/rowsk.hip` and `tools/tests/build/test_bu01_kernel_units.py` (a lab tool and a test also depend on it).
- `moe_lane_quant.h`: moe-remote CMakeLists.txt and component.toml as well as moe_remote_gpu.h.
- `moe_lane_front.h`, `moe_lane_reduce.h`, `moe_lane_host.h`: moe_remote_gpu.h only (moe_lane_common.h is included by all of them).
- `gemv_geometry.h`: moe_remote_gpu.h, gemv_geometry_test.cpp and `bc-gfx12/bc_moe_gemv.hip` (a second component depends on it).
- `rad46_rows_policy.h`: moe_remote_gpu.h, test_rad46_rows_policy.cpp, README.md.

Deleting the lane headers therefore also touches the gfx1030 lab row kernel, the BU01 kernel-unit test and the bc-gfx12 GEMV source.
That is a finding for the deletion register, not a decision here.

Per-function labels from the production 27B, as a drafting aid, are kept in scratch and were audited against the source: of 41
excerpt requests, 34 produced an answer and 7 (the largest lane blocks) ran out of output budget with no answer, so they are
unclassified by it. Nothing in the table above depends on those drafts.

## F0 deletion impact of the lane and row headers (drafted by the local 27B session, spot-checked)

Full register: scratch `deletion-impact.md`, read in full by its author with grep-cited consumers. Checked by me against the source:
`bc-gfx12/bc_moe_gemv.hip:13` includes `gemv_geometry.h`, and `lane_publish_done` (`moe_lane_reduce.h:158`) is launched only from
`moe_remote_gpu.h:1180`. Findings:
- `gemv_geometry.h` is the only header with a production consumer outside the helper: the bc-gfx12 GEMV pre-launch check includes it. Keep or relocate it (no HIP content).
- The other eight break only the helper's lane compute (the deletion target) plus guard and test wiring (moe-remote CMakeLists, component.toml, test_bump_gates.py, model_constant_guard.toml).
- `tools/lab/radiance/gfx1030/rowsk.hip` calls `lane_moe_rows_w4`, a kernel the header set no longer matches by name (grep only, not build-verified); it is in no build target and should go with its guard entry. `gen_golden_main.cpp` carries an unused `moe_remote_gpu.h` include.
- **Completion hand-off:** `lane_publish_done` publishes the `done_sequence` the retained engine-side join waits on. The native expert graph's completion must reproduce that release (and the RAD20 park limit) or the join hangs. This is an F3 requirement.
- Native counterparts named by the register: libr4d `r4d_moe.hip` scatter, `moe_gemm_q_kernel`, down-decode, w4 rows kernel and band selection; `r4d_fused_quant.hip` gated quant; `r4d_moe_gather.h`; `libref/ref_moe.cpp` for card-free numerics.

## F1 so far: host-only native build

Built from the composed source with `RAD_WITH_HIP=OFF`, devices masked (ROCR_VISIBLE_DEVICES=99, HIP_VISIBLE_DEVICES=99),
RAD_TEST_STRICT=1, OMP_NUM_THREADS=2, six jobs at low priority, in task scratch; the primary and installed trees untouched. The
core, `host_experts_test` and `runtime_test` build; configuring needs the serving and cache-method cmake files the BigCherry lane passes
(`BC_SERVING_V2_CMAKE`, `BC_KV_CACHE_CMAKE`), so the native host target must pass them too.

With no CPU kernel libraries built both tests fail the strict artifact check (missing libavx, libref, libquant). With libavx and libref
built, `flash_next_experts_declare_on_libavx_alone` skips: **libavx declares no `gated_had_quant_i8g`**, the quantiser the int8 routed
arm needs (`host_experts_test.cpp:197-198`). So the quantised W4 routed arm has no host row in this build. It is recorded as a named
gap; a custom executor is not the answer.

## Remaining F1 work

BF16 routed declaration through the native Builder with external route ids and weights and synthetic operands bound to real Program
handles; an issue through the native context on the host backend; mutation-sensitive tests; native CMake target with whole-archive
rad_core; row and operand receipt. F2 interface questions are collected when that exists. No F2 until F0 and F1 are reviewed.
