---
id: ENG11
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-08T11:37:39.305808+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: reproduce managed 200 tok/s baseline

## Description

Qualification slice, not a second implementation owner. Coordinate RSC35 and RUM36; evidence PR 2470, opt-in PRs 2445/2453/2454.

## Steps

Reconcile private runtime against current pin/main. Verify 2x7900 XTX + R9700, IQ8R, 336 helper units, U2 DFlash2 d3, artifacts, graph winners and placement. Run repeated isolated baseline with fresh plans and exclusive GPU lease.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Compare output IDs and top logprobs, repeat single/multistream tests, record engine/wall rates and step timing.

Stage-1 card-free: compile+execute native_prequeue_contract_test.cpp under C++17 with -Werror; pytest -q tools/tests/radiance/test_eng11_native_prequeue.py; compile/link both R3MOE_NATIVE_PREQUEUE=ON and OFF against 2.6.0 native core with rad0102 table claim. This verifies compilation and CPU-only contract, not hardware activation. Follow with exclusive-lease integration, quality and repeatability gates from ENG11.

## Effort & Risk



## Standards



## Acceptance Criteria

Reproduce 200.229 tok/s within measured repeatability at matched quality or document exact blocker; report managed artifact identity and placement. No activation implied.

## Notes

Programme: Qwen4 DFlash2 tree and persistent speculation (ENG11–ENG17; final serving acceptance RSC37). Prerequisites: coordinate RSC35 and RUM36. Unblocks hardware comparisons in ENG12–ENG17 and RSC37. ENG12 declaration work and ENG14 offline prototype may proceed independently.

2026-12-08 ENG11 card-free stage: whole-expert exactly-once CPU regression passed; default-off combined rad0101+rad0102 source selection verified 45/45 clean against the current Radiance pin. Baseline gaps and hardware re-entry gates: docs/evidence/2026-12-08-qwen4-managed-baseline/README.md. The native IQ8R M16 prequeue caller was not yet integrated at this stage; exact model conversion and integrated GPU comparison remain outstanding. Keep ENG11 pending; no production activation or 200.229 tok/s reproduction claim.

2026-12-08 ENG11 follow-on card-free config slice: retained measured heat SHA256 and added fail-closed heat identity, explicit histogram-off and measured helper small-row arm inputs in the existing 2x2 generator; 16 focused source/recipe/admission/config tests pass and combined gfx1100/gfx1201 host/device syntax composition passed. Evidence: docs/evidence/2026-12-08-qwen4-managed-baseline/REPRODUCE.md. Integrated native IQ8R prequeue remained blocked at this stage; exact model reproduction still blocked; pending.

2026-12-09 first opt-in native IQ8R prequeue caller stage: native registry-backed small lane staging, static-generation device-table ownership, mapped cancel/publish limit with stream drain, default-off CMake build selection. Card-free Claim lifetime/cancellation test, Python default-off gate and HIP ON/OFF compile/link passed. No GPU execution or 200.229 tok/s reproduction. See engines/radiance/components/moe-remote/NATIVE_PREQUEUE.md. Outstanding: managed composition build, live-generation/queue ownership acceptance, GPU cancel/reopen and quality parity, repeated end-to-end performance.

## Change Log

- 2026-12-08T11:37:39.305808+00:00 (created-by): Created by agent
- 2026-12-08T11:44:33.732714+00:00 (updated-by): Updated: section:notes
- 2026-12-08T12:19:19.224934+00:00 (updated-by): Updated: section:notes
- 2026-12-08T12:26:38.481018+00:00 (updated-by): Updated: section:notes
- 2026-12-08T13:40:33.703530+00:00 (updated-by): Updated: section:notes, section:validation
