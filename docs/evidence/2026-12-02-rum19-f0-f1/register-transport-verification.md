# Independent companion GEMV/transport verification

2026-12-03. RUM19 F0 documentation candidate, reviewed by Codex. No GPU, build, performance remeasurement, commit or push. RUM19 and its design/cutover/parity gates remain pending/UNKNOWN. This does not finish F0 or authorise legacy deletion.

The [52-entry companion candidate](preservation-register-gemv-transport.md) starts from the ignored register-corrections draft. The separate lanes-v2/A2 publication is outside this slice; neither is copied or changed here. Earlier authors' T1/T2/UNV labels describe their reads, not independent verification of the whole inventory.

## Direct checks and applied findings

All excerpts retain original source line numbers in [portable source anchors](register-transport-source-anchors.md); full-file digests, inspected legacy Git identity and receipt identities are in [source identity](register-transport-source-identity.json). Native Git identity is unavailable. These source identities do not assert an installed runtime identity.

| Candidate location | Independent result and source ranges |
|---|---|
| A2 native-gap bullet, rows 8/20, risk 1 | Applied bounded absence wording. Grouped GEMM accepts W4NL64/E4M3: native libr4d/r4d_moe.hip:2876–2898,3235–3241. Operand acceptance is present; specialized replacement and parity are not established. |
| Row 8 and risk 1, libhalo alternative | Applied parts1/token-or-sorted wording. native libhalo/halo_moe_gemv.hip:256–328, especially 269,278,287,289–292,300. parts1 excludes the legacy fused GU parts2; it does not imply down-only. |
| Row 8 and risk 1, parent/build gates | Confirmed native libhalo/halo_moe_gemm_q.hip:1075,1280,1426,1432–1435 and libhalo/CMakeLists.txt:1–32. INT8 activation, parent geometry, automatic form, two classes and gfx11 restrictions remain. |
| Row 8, libr4d alternative | Confirmed native libr4d/r4d_moe.hip:1870–1912,2918–2926,2990–3017,3229–3241; separate BF16/per128 path has parts and token/sorted order. Codebook values agree with legacy moe_lane_gemm.h:32–33 and native halo_args.h:279–281. No W4NL64 decode parity follows. |
| A2 T-count bullet, rows 8/10, risk 1 | Repaired residual blanket dispatch wording. legacy moe_remote_gpu.h:51–93,867–907 and worker_lanes.h:245–257 show class capacity for small lanes, request-row large-lane threshold, rowk precedence and independent GU/DN selection. 1–32 is a comparison domain, not guaranteed W4H2 dispatch. |
| Risk 1 and global historical boundary | Historical component.toml:125–131 numbers preserved. Three tracked RAD23/RAD06 receipts have performance_admitted:false at line 5 and FP8/IQ4R model at line 16. They are not admitted W4 controls. |
| Row 13, row 41 and global equality boundary | Removed safe-port inference from historical bit-identity and labelled independent equality UNKNOWN. Managed long-rows rewrite: components/libr3/native/r4d_moe.hip.rw:277–320. No device equality was tested. |

No dispute with the earlier six scoped repairs. Extra changes qualify verified residual dispatch, equality and historical/live-deployment overstatements. Original ignored draft and external originals remain intact. All 52 rows are preserved; no compute implementation or setting is changed.

## Search limits and remaining gates

Implementation-absence language applies only to the supplied native snapshot and inspected managed providers. Direct symbol search found no r4d_moe_gemm_pin_long_rows in that native snapshot. The inspected W4 launches distinguish grouped W4NL64 support from the characterized libhalo INT8 and libr4d BF16/per128 alternatives. This is a bounded static inventory, not a proof of universal absence.

Exact arithmetic, transport parity, active per-card settings, performance, native worker integration, row admission and deletion/cutover design remain UNKNOWN. KEEP/RETIRE/PORT entries are preservation recommendations gated by the parent plan, not actions executed here. Historical fixture settings and source status=validated do not establish live deployment.

## Validation

Validation receipts will be appended after the full masked suite and touched/catalogue guards finish. No new tests are needed for this documentation-only change.

Observed final checks:

- `HIP_VISIBLE_DEVICES=99 ROCR_VISIBLE_DEVICES=99 PYTHONPATH=tools python -m pytest tools/tests/core tools/tests/lab -q`: **2 failed, 1095 passed, 12 skipped, 328 subtests passed**, 158.73 s. Failures: `NativeJobFileTests::test_every_recipe_arm_file_is_what_the_recipe_writes` and `NativeKldJobTests::test_each_arm_file_is_the_base_config_with_its_changes`. They report stale native-KLD arm/base configuration; tests and all their Radiance lab/config inputs have no task diff against HEAD. Required full-suite gate is not passed.
- Docs catalogue plus hygiene suites: **35 passed**. Model-constant and catalogue-snapshot guards: **19 passed**.
- Quick check: both engine patch catalogues and lab-worktrees pass. Tooling hygiene fails on existing fixed-parent-depth/user-folder rules in power_cmds.py, power_transaction.py and pin_bump.py; no task diff in those files.
- Staged forbidden-term scan and final whitespace checks pass. Original draft digest unchanged; row IDs remain exactly 1–52.

Logs are retained with the explicitly requested finish report in task scratch, not promoted to performance evidence. Tests ran in live exec sessions, without shell background detachment. No shell-detach SIGINT/QUIT ignore was introduced.

**ready to ship: no** — full validation and quick hygiene remain red. Candidate documentation is published in the tracked evidence namespace for review; no commit or push was performed.
