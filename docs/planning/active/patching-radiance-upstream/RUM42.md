---
id: RUM42
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-07T13:05:38.872511+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: M
priority: P2
---

# Upstream seams that let libr3d-bc drop its last rewrite residue: activation allocation extent (MoE) and settings-driven instantiation (attention)

## Description

RCS29 moves libr3's kernels into libr3d-bc as libr4d's own units plus as little rewriting as possible. Two residues remain that only an upstream (or engine) seam can remove: (1) the MoE grouped GEMM's activation tile allocation extent in shared memory (libr3 block 7, kept in libr3d-bc as native/r4d_moe.hip.rw, measured +1.8 to 2.5 percent on Flash-Next gate_up), (2) the attention prefill instantiation chosen by the attn_native manifest setting, read by an owned launcher through the process-wide accessor bc_engine_settings_snapshot() (RCS29 S08a). This item proposes the seams and retires the residues.

## Steps

- [ ] 1. Allocation extent: propose to upstream a plugin-overridable activation allocation extent for the grouped MoE GEMM (default: the current extent, addressing unchanged: stage8_store and frag keep lds_pitch). libr3d-bc then supplies the half-staging extent (bcg_moe_act_extent_row) and native/r4d_moe.hip.rw is deleted. Evidence: docs/evidence/2026-12-07-rcs29-moe-w4i8-ab and 2026-12-08-rcs29-moe-w4i8-rows. Note: it is an allocation extent (later shared arrays, register allocation, occupancy), not a pitch, and no bank-conflict claim is made.
- [ ] 2. Settings: replace the owned attention launcher's accessor call with an engine-passed setting (a RadArgs field or plan fact), or manifest-driven row registration once the plugin load order is verified (when the engine's bc_serving_engine_settings is populated relative to rad_kernel_at). Then libr3d-bc no longer includes bc_engine_settings.h.
- [ ] 3. moe_cfg.cpp (RCS29 S07c) duplicates libr4d's five untuned defaults of r4d_cfg_gemm (wv 1, sk 0, mb 0, npw 1, nt 1) because libr4d defines r4d_cfg_gemm only in the whole row table; ask upstream to move it to a header or a small unit the plugin can build, then delete moe_cfg.cpp and its pin test.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per step: the libr3d-bc unit builds without the rewrite block or accessor; per-kernel asm of every instantiation equals the previous owned form (descriptors included); the S07b served ABBA (Flash-Next tp2 int8 route, same prompts) is the Gate E check that nothing regressed.

## Effort & Risk

Medium. Upstream may not want an extent override; fallback is to keep the one-block residue, whose guard test equates it with libr3's until S14 and then pins its own semantics.

## Standards



## Acceptance Criteria

native/r4d_moe.hip.rw, the attention launcher's accessor call and moe_cfg.cpp are gone from libr3d-bc, each replaced by the upstream or engine seam, with asm identical to before.

## Notes



## Change Log

- 2026-12-07T13:05:38.872511+00:00 (created-by): Created by bigcherry-2
- 2026-12-07T13:05:52.896064+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
