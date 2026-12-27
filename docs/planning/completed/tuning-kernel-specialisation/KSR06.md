---
id: KSR06
order: 0
plan: tuning-kernel-specialisation
state: superseded
created-at: '2026-12-22T14:26:42.942087+00:00'
breadth: ''
skill: ''
created-by: bigcherry-1
priority: P1
work: M
---

# Kernel library boundaries: stop features and concerns bleeding between libraries, serving and the helper

## Description

Owner 2026-12-23: the libraries must be tight and must not bleed features or concerns. Rules: docs/reference/engines/radiance/KERNEL_LIBRARIES.md (rules 1, 5, 6, 7 are this item's; shims are GLM11, layout and shadows are KSR05).

Found on main 641d4ef1e, card-free:
- libr2d-bc includes ../moe-remote headers (w4 decode, gemv rows and bands) and compiles libr3d-bc/r4d_cfg.cpp and libr4d-bc sources.
- libr3d-bc and libr4d-bc include ../libr2d-bc/r2_w4_gemv_launch.h; libr4d-bc compiles libr2d-bc/r2_w4_rows_contract.cpp.
- libr3d-bc/r3_moe_settings.h includes ../serving/bc_engine_settings.h, and moe-remote includes libr3d-bc/r3_moe_settings.h.
- All three -bc libraries export helper configuration functions (shim/bc_helper_config.cpp) that the helper looks up with dlsym: helper policy inside a kernel library.
- Rows and files named for models (nck_rows.h and *_nck_bc rows, drafter wording in attn_decode_rows.cpp); selection use of model names not yet checked.
- Installed 2120.2.1: libr4d-bc.so carries gfx1100 and gfx1201, libr3moe.so carries gfx1030, gfx1100 and gfx1201.
- 16 managed patches edit upstream library sources (libr4d, libgeneric, kernelcommon).

## Steps

1. (Done, #3486) Guard: one small test (rules 1, 2, 6) listing today's exceptions; it fails on a new one, and each later step removes its entries. No other gate.
2. (Partly done: w4, mailbox and mxfp4 headers moved; the launch header and row contract in libr2d-bc remain) Shared W4 code (launch, contract, settings, IQR layout helpers) moves to one directory, components/kernel-shared, with its own headers; libraries include only it and the SDK.
3. Helper settings: the settings type moves to kernel-shared; then decide per setting whether it is a per-operation attribute or an engine plugin option, and remove the dlsym export. Disprove first: list every reader of the exported state.
4. (Done, see Notes) Model names: show from the selector whether any name affects choice; rename rows and files by operation; row names that configs or records cite move with them in the same change, no aliases.
5. (Done, see Notes) Test and probe kernels: confirm none is in a shipped binary (kernel list of each installed library).
6. Upstream patches in libraries: one line each on keep (override cannot do it), move to an override, or drop. Moves are separate slices under KSR05.
Order against others: see "End state and order" in KSR05. Earlier note: after the KSR05 card split (it moves the same files); step 1 may go first. One PR a step.

## Detailed Solution & Technical Design

Dependency direction: serving, moe-remote -> kernel ABI -> libraries -> kernel-shared -> SDK/upstream headers of the library's own card.

kernel-shared holds source only and builds no library of its own; each library compiles what it uses for its one card. It takes: W4 GEMV launch and row contract, the MoE helper settings type, IQR layout and cfg helpers used by more than one library. It takes no policy and no model names.

Moves are pure: same translation units, same flags, so the proof is identical kernel resource records and identical kernel choice per rank, with no card timing.

Helper settings (step 3) is the one behaviour change. Today the helper installs native/fp16/ahalf forms and a probe switch into the library before callbacks run. A library that cannot read a setting per operation refuses the form before enqueue, as RUM26 does; no silent default.

Failure behaviour: a missed include fails the build; a row lost in a move shows in the kernel-choice comparison and stops the step.

## Code Samples & Guidance

```
# guard test (tools/tests/release/test_kernel_library_boundaries.py)
for lib in built_kernel_plugins:            # from the component build, not the install
    assert len(device_archs(lib)) == 1 or lib in KNOWN_MULTI
for src in components_that_build_kernels:
    for inc in quoted_includes(src) + compiled_sources(src):
        owner = component_of(resolve(inc))
        assert owner in (component_of(src), 'kernel-shared') or (src, inc) in KNOWN_CROSS
        assert not is_under(resolve(inc), 'engines/radiance/shim') or src in KNOWN_SHIM
# a KNOWN entry that no longer matches anything also fails, so the lists only shrink
```

```
# step 2 move proof, per library
before = resource_records(lib_old); after = resource_records(lib_new)
assert before == after
for config in shipped + served: for rank in config.ranks:
    assert chosen_kernels(old, config, rank) == chosen_kernels(new, config, rank)
```

## Files

docs/reference/engines/radiance/KERNEL_LIBRARIES.md, engines/radiance/components/{kernel-shared,libr2d-bc,libr3d-bc,libr4d-bc,moe-remote,serving}, engines/radiance/shim/bc_helper_config.*, tools/tests/release/.

## Validation

Smallest disproving test per step: build the libraries before and after, compare kernel resource records and the kernel chosen per operation and rank for every shipped and served config. Any difference the step does not name stops it. Step 3 additionally: helper canary on Flash-Next with each helper card, output identical. Guard test proves itself by failing when an exception is added.

## Effort & Risk

M. Risk: moves collide with KSR05 and RUM26 edits in the same files; keep steps small and ordered. Step 3 touches the helper hot path.

## Standards

docs/reference/engines/radiance/KERNEL_LIBRARIES.md.

## Acceptance Criteria

No library or kernel component includes or compiles another's source except kernel-shared; no serving or helper header in any library; no helper-policy export; one card per built library; no model name in selection, file or row names; the guard test has no exception entries left except shim headers, which GLM11 removes, and entries with a written reason.

## Notes

### Selection and shipped code audit (2120.3.1)

Step 4. In core/plugin/select.cpp, the selector matches the op and domain, resolved geometry, card facts and constraints. Plugin order, priority and declaration order break ties. The selected row name goes into the result. No model predicate found for these rows. In libr3d-bc/attn_decode_rows.cpp the Qwen35 DFlash2 mention is descriptive. Replace it with the E4M3 windowed split-KV geometry. Preserve explicit row pins by updating references in the same change.

Proposed names for review before editing
- libr3d-bc/nck_rows.h → grouped_quant_and_gdp_rows.h, nck namespace → grouped_quant_and_gdp. Replace _nck_bc with _bc on the twelve macro rows plus the five explicit rows. Use _g32_bc for quant_act_fp8 and relu2_clamped_quant_fp8, _top10_bc for router_sigmoid_gemm_topk_scatter. Check uniqueness against the full table first.
- libr2d-bc/nck_mx_rows.h → mxfp4_rows.h, nck_mx.cmake → mxfp4.cmake, bc_nck_mx.h → bc_mxfp4.h, nck_mx_shape.cmake → mxfp4_shape.cmake. Drop _nck from the four experimental names. Change local variables and includes together. Retain upstream ABI names.
- No literal _nck_bc in shipped configs. Row references are in tools/tests/release/fixtures/{libr3d_bc_row_answers,shipped_graph_selections}.json, test_libr2d_bc_moe_rows.py, test_libr3d_bc_reference_rows.py and docs/design/radiance-libr3-row-disposition.md. Path references include both components, engine.toml, test_nck06_tp3.py, test_libr4d_bc_rows.py and test_kernel_library_boundaries.py. Preserve historical events.

Step 5 fails. Read all 15 installed kernels/*.so with llvm-readelf and the code-object reader from tools/lab/radiance/lds_check.py for gfx1030, gfx1100 and gfx1201. Counted 34,081 kernel descriptors across objects (.kd, deduplicated per object). libavx and libref have no device descriptors. None of run_tile, new_kernel, ref_kernel, publish_like, request_reader or late_lane_reader from standalone tests appeared as those kernels. A name search for test/probe/bench alone misses two diagnostics. On all three targets libr3moe.so contains mailbox_mask_ref_kernel and mailbox_shadow_rows_kernel. moe_mailbox_ops.hip registers mask-only capture/restore and shadow comparison. See rad0004_moe_remote_diagnostics. Separate diagnostic registration and callers before removing them. route_observe_kernel counts routes and needs its own policy review for calibration. Presence does not imply execution in normal inference. No removals in this audit.

Step 5 follow-up. Only rad0004 declares the mask and shadow operations, under BC_MOE_REMOTE_DIAG. Pass the diagnostic recipe definition to the HIP compiler as well. For each of gfx1030, gfx1100 and gfx1201 the stock mailbox translation unit contained 13 device kernel descriptors against 15 for diagnostics. The exact set difference was mailbox_mask_ref_kernel and mailbox_shadow_rows_kernel. Stock host objects omitted both row names. The separate route observer remains for calibration.

Step 4 verification. No old row key occurred in the plan cache or installed calibration, helper profiles, heat or shipped YAML. The 17 renamed gfx1100 rows declare no tunable axes, so the selector skips name-based tuning cache lookup. Migrated both repository fixtures directly and checked the gfx1030 helper table and gfx1100 table against them. Device comparison with 2120.6.0 matched all 2253 gfx1030 and 16577 gfx1100 functions and descriptors. The group-32 constraints and fused shape reader now live in kernel-shared/mxfp4.

2026-12-27, merged into [KSR05](../../active/tuning-kernel-specialisation/KSR05.md). Done here: the guard, the names, the test kernels, the W4, mailbox and MXFP4 headers. Open and moved: the W4 launch header and row contract, the export of the helper settings, one decision for each patch on library sources. The settings type itself is KSR08 PR 4.

## Change Log

- 2026-12-22T14:26:42.942087+00:00 (created-by): Created by bigcherry-1
- 2026-12-22T14:27:06.619761+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria
- 2026-12-22T20:48:00.561095+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:17:35.100039+00:00 (updated-by): Updated: section:notes
- 2026-12-23T00:12:56.522230+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:52.252777+00:00 (state-transition): State: pending → superseded
