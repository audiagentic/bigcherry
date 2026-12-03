# RUM19 F0 register v2 — independent source verification

2026-12-03; Planning review RV4953. Documentation candidate only. No GPU, commit or push.
RUM19 remains pending. This review admits neither device equality nor current performance,
and does not freeze the matched W4 baseline or authorize H5 deletion.

## Publication and provenance

The established F0/F1 evidence destination owns these candidates:

- [Lane and row register v2](preservation-register-lanes-v2.md): 19 entries, dispatch boundary and risks.
- [Companion A2 table](qbig-register-a2-corrections.md): 26 corrections, with earlier actions labelled historical.
- This verification and [source SHA-256 identity](register-v2-source-sha256.json).

The [existing F0/F1 page](README.md) owns release identities and Runner consumers. Other F3/F4/F5
pages retain their own scope. External `lib/preservation-register-gemv-transport.md` owns GEMV
variants/settings, tuning and its transport rows 49–52. References to that sibling are explicitly
external; publishing this slice does not approve the sibling's entire text. Original drafts and
external sources were preserved. Historical Slice A is superseded by the corrected A2 table and
is preserved in the external author report rather than republished as current specification.

Legacy/managed source was read directly from the supplied project main snapshot at
`6c09193e944ee5100992dcae5ef4c6ec296e7394`. `src/` means the supplied composed native tree
without Git metadata. Legacy `components/` paths below are relative to `engines/radiance/`;
unprefixed helper filenames are under `components/moe-remote/`. Digests identify source bytes,
not an installed release, compilation, live manifest or actual executed row. Machine-local roots,
input-original digests, full inventory and command logs remain in the requested local finish report.
All entries below were checked directly; the author's application report was not treated as proof.

## Lane/row verification matrix

| Entry | Direct source checked | Independent finding and disposition |
|---|---|---|
| W4-1 | `moe_lane_gemm.h:675-710`, `moe_remote_gpu.h:898-983`, `rad46_rows_policy.h:15-52`; `components/libr2/CMakeLists.txt:24-61`, `units.txt:5` | OutputLane N128/K128/RB8 and production policy branch exist. Requires row-kernel enablement and geometry; arch metadata is not deployment. Managed gfx1030 builds rewritten r4d_moe, not proof of eligible execution/parity. KEEP pending per-card evidence. |
| W4-2 | `moe_lane_gemm.h:834-865`, `rad46_rows_policy.h:20-52`, `moe_remote_gpu.h:929-950,1094-1113` | Quad16 N32/RB16; Quad8 GU-only sweep. Recomputed integer endpoint differences GU 690/−4896, DN 356/−467; integer crossovers GU 309/DN 922. One large-endpoint observation favors OutputLane. RAD49 40-request equality/9% gain is a source-comment claim. |
| W4-3 | `moe_lane_gemm.h:998-1030`, `rad46_rows_policy.h:37-52`, `moe_remote_gpu.h:216-229,951-972` | RowLane is replay-sweep only; Production returns OutputLane or Quad16. Candidate status retained. |
| W4-4 | `moe_lane_rows_stock_replay.h:1-25`, `moe_remote_gpu.h:984-993,1114-1122` | StockReplay diagnostic only. Separate historical GU 2563→1911 and 1924→1765; DN 1994→1568 and 1568→1406. No joined GU series or admitted present-day win. |
| W4-5 | `moe_remote_gpu.h:898-907` | Fail-closed positive/bounded/K128 geometry; does not prove numerical precision. KEEP guard; correctness UNKNOWN. |
| GEMV-B | `moe_remote_gpu.h:51-93,867-894,996-1017,1125-1140`; `worker_lanes.h:248-255`; `gemv_geometry.h:198-245`; `components/serving/serving.cpp:120-124` | Small-lane class capacity differs from large-lane request rows. rowk wins; GU/DN selected separately before writers, checked fallback/refusal. W4H2 needs enabled variant and eligibility. Typed large-window default 32 differs from component default 0; neither proves live dispatch. |
| Q-1 | `moe_lane_quant.h:13-118`, `moe_remote_gpu.h:1055-1079`; `src/libr4d/r4d_fused_quant.hip:95-110,280-316`; `components/libr3/r3_compat.h:47-79`; `src/libr3d/r3d_quant_fp8.hip:469-472`, `r3d_gated_had_quant_fp8.hip:69-89,118` | Early return is **line 81**, not 82. Legacy and libr4d use division-form SiLU then BF16 product rounding; upstream libr3d plain uses reciprocal multiplication, rotated form uses an unrounded product and n=128. Source-level counterpart, not exact scheduling/arithmetic proof; no measured WIN. KEEP device-time exit; UNKNOWN. |
| F-1 | `moe_lane_front.h:218-340`, `moe_remote_gpu.h:733-814`; `src/libr3d/r3d_moe_scatter.hip:1-110`; `src/libr4d/r4d_rows.cpp:10431-10446` | Actual kernel lane_front_small fuses mailbox activation copy/table select/routing. Small/class-capacity gate ≤8 and capacity×top_k≤256. Native scatter small form fuses histogram/prefix/placement and optionally inverse; gather is separate output folding. Historical equality is not an independent oracle. KEEP transport obligations; whole-front parity UNKNOWN. |
| F-2 | `moe_lane_front.h:147-214`, `moe_lane_reduce.h:9-13`; native scatter as above | Legacy non-fused scatter uses atomic cursor: grouping/inverse analogue does not establish stable within-expert order. Current prefix saving UNKNOWN; ~43 µs describes the old serial prefix only. |
| F-3 | `moe_lane_front.h:119-145,247-287` | Generation-checked table banks are distinct from sorting and masking. KEEP transport. |
| IO-1 | `moe_lane_front.h:8-72`, `moe_lane_reduce.h:43-146`, `moe_remote_gpu.h:755-790` | Vector 16-byte mapped-memory movement exists. 0.35–0.8 ms, ~12 GB/s and bit identity are historical source claims. Device equality/current gain UNKNOWN. |
| IO-2 | `moe_lane_front.h:73-116`, `moe_remote_gpu.h:759-777`; `src/libr3d/r3d_moe_gather.hip:1-19,89-100` | Sparse input copy requires VECIO, sparse_act and non-fused large lane. Native gather folds expert outputs; it does not replace input-copy traffic. KEEP transport; require independent bytes/latency evidence. |
| IO-3 | `moe_lane_reduce.h:25-146`, `moe_remote_gpu.h:1154-1174`; native gather above | Slot-order FP32 fold/BF16 narrow is an analogue. Legacy route-less tokens unwritten vs native zero; drains and chunk releases remain obligations. M129 cause/fix not proved here. |
| C-1 | `r3_moe_worker.cpp:585-598`, `worker_lanes.h:225-234`, `worker_combine.h:99-105`, `combine_f16.h:1-69` | cfg.combine, participant bounds and AVX2/F16C required. BF16 inputs combine into FP16 with fallback marker; tuning leaves alone do not enable it. KEEP encoding/fallback/overlap; UNKNOWN replacement exactness. |
| R-1 | `worker_lanes.h:245-341`, `moe_lane_reduce.h:159-169` | Prequeued waits park/drain with publish limit; trace store remains before done_sequence release. ~10/95 W and 0.3%/+85 W are historical component statements, not new measurements. |
| R-2 | `r3_moe_worker.cpp:604-608`, `component.toml:237-240` | QueueWarm remains wired, default-off and historically shelved. Recommend deliberate retirement, not dead-code status or re-enablement. |
| R-3 | `worker_lanes.h:248-270`, `moe_remote_gpu.h:579-630`, `component.toml:289-298` | Queue depth four at fixed class capacity; up to four class sizes. Open/enabled lanes allocate buffers and verify shared footprint. ~25% padding cost is historical. KEEP lifecycle. |
| T-1 | `moe_remote_gpu.h:1468-1510`; `src/libr4d/r4d.h:703-712`, `r4d_moe.hip:3095-3145,3219-3221`; `components/libr3/native/r4d_moe.hip.rw:277-320` | Stock prefill/down pins exist; helper applies down pin unconditionally, default true. Long-row pin/split belongs to managed libr3 rewrite and was not found in supplied src. Preserve applied values, not just symbols; cutover UNKNOWN. |
| T-2 | `worker_plugin_config.h:18-20`, `components/libr3/native/r4d_moe.hip.rw:156-161,265`, `component.toml:328` | native/fp16/ahalf supplied to managed provider; native arm requires !I8 && W4==2 && settings.native. Not universal stock-native staging. No separately admitted gain; cutover UNKNOWN. |

Component enablement, validation labels and historical figures were checked directly at
`component.toml:105-193,208-240,269-298`. Three cited RAD06/RAD23 run JSONs have
`performance_admitted:false` and identify the FP8/IQ4R checkpoint, not the W4 control.
Architecture metadata (`archs.yaml:14-36`) and example fixture (`helper_settings_test.cpp:144-168`)
do not prove live deployment. Native selection at `src/core/plugin/select.cpp:195-226` is first
eligible library, priority within that library; `src/core/runtime/issue.cpp:1282,1295` issues once
and aborts on negative status, not a lower-library retry.

## Companion correction verification matrix

| A2 rows | Direct checks and result |
|---|---|
| 1–4 | `moe_lane_gemm.h:32-33,404-447`; `src/libhalo/halo_args.h:279-281`, `halo_rows.cpp:10157-10169`; `src/libr4d/r4d_moe.hip:1870-1912,2876-2926,2996-3017,3229-3241`: 16 entries, weight K64 vs activation K128, correct partial-dot indexing, one-token parts/token-or-sorted semantics and W4==1 codebook. |
| 5–6 | Native W4NL64 grouped GEMM accepts E4M3 via launch<2>; complete-cell decode-GEMV replacement not identified in inspected supplied source. Four-way limitations retained. Historical missing-v2 finding is now resolved by the published candidate; not evidence that the current file is absent. |
| 7–10 | Direct front/reduce/native scatter/gather bodies and managed rewrite checked as above: output gather is not input copy; long-row pin managed-only; completion trace remains; fused mailbox gap separated from native fused routing. |
| 11–13 | Policy constants/dispatch checked above; `src/libhalo/halo_moe_gemm_q.hip:1075,1280,1423-1436`, `halo_moe_gemv.hip:256-307`: parent automatic/decode/two-class/pin gates, parts==1, INT8, K≤4096, E4M3 K64 scales, routed-row band. Legacy request/class-capacity distinction, rowk precedence and independent stages retained in row 13 itself. |
| 14–17 | `moe_remote_gpu.h:470-535,579-630,1376-1378,1764-1778,1884-1909`, `gemv_geometry.h:198-245`: full-width stored expert, persistent per-lane buffers, maximum scratch, private stream/pinned staging/event completion and both-parity eligibility. This verifies the mechanisms cited in A2, not all prose in external sibling rows 49–52. |
| 18–20 | Native down-tile conditions at `r4d_moe.hip:3095-3141`; `combine_f16.h:17,43-64`: ≥65520 overflow/infinity gate for combine row, NaNs do not compare true; scalar conversion helper handles infinity before finite overflow but scalar **row** separately flags it. Actual fused kernel name at `moe_lane_front.h:224-231`. |
| 21–24 | Architecture/fixture checked above; project-relative RUM19 plan read directly for preservation, first-eligible, prequeue, transport and blocked/parity requirements. PR #2119 live state/device completion remains UNKNOWN; no inference from code. |
| 25–26 | Run JSON admission/model fields directly checked; `moe_lane_gemm.h:8-18,424-447`, `component.toml:108`: declaration at 424, load at 428; no use of Runner 379–382 as GEMV description proof. |

No unresolved source-file citation is silently treated as verified. Exact historical audit-session
activities, omitted raw performance observations, live settings, PR status and GPU results cannot
be independently established by this static pass and remain historical or UNKNOWN as labelled.
Search negatives are limited to the supplied source; source presence is not runtime eligibility.

## Remaining prose repairs in publication copies

The opening native gated-quant statement is conditional on lane quant being disabled or ineligible
(`moe_remote_gpu.h:1055-1079`). Alternative-kernel mismatches are stated separately: libhalo differs
in activation dtype/parts/ISA scope; libr4d one-token differs in weight-scale plane, while sharing
E4M3 activation and parts/order handling. This avoids implying that every operand differs.

## Validation receipts

- Full run: `HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' PYTHONPATH=tools python -m pytest tools/tests/core tools/tests/lab -q`:
  **2 failed, 1095 passed, 12 skipped, 328 subtests passed**, 164.28 s.
- Failures: `test_job_files_use_serving.py::NativeJobFileTests::test_every_recipe_arm_file_is_what_the_recipe_writes`
  (stale 27b-native-kld/reference) and
  `test_native_kld_job.py::NativeKldJobTests::test_each_arm_file_is_the_base_config_with_its_changes`
  (base YAML/arm mismatch). All 35 relevant test/generator/config inputs are byte-identical to HEAD.
  They were not changed, excluded or waived by this documentation task.
- Masked targeted suite: testing-reference authority, tooling boundaries, model constants, hygiene
  (forbidden terms and privacy), and docs catalog: **67 passed**, 2.28 s.
- Local document checks: **11 baseline guards pass; all 10 named mutants rejected**: Q-1 equiv/WIN,
  wrong early-return citation, lost class capacity, unbounded absence, lost A2 row-13 rowk,
  geometry-as-precision, dead QueueWarm, unqualified VECIO equality, wrong overflow threshold,
  sorted-only activation order. These check document regression sensitivity, not kernel numerics.
- Final candidate relative links resolve; all five preserved draft/external input hashes and all 40
  compact source/admission hashes are unchanged. Staged forbidden-term scan and diff whitespace
  checks pass.
- Planning review RV4953 closed with documentation corrections incorporated and the failed full gate
  explicitly retained. Ledger event `chg_20261203_120629_prepared-the-corrected-lane-an_6892`
  recorded through authority; `sync_ledger` succeeded without warning.

Full logs, local claim-check script/JSON and original-preservation receipts are saved beside the
requested incremental finish report. This candidate does not claim a green full suite.

ready to ship: **no**
