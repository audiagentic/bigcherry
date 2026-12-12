---
id: RUM41
order: 0
plan: patching-radiance-upstream
state: deprecated
created-at: '2026-12-07T05:08:33.938562+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P3
---

# Own head_dim-128 E4M3 fused qkv_norm_rope_kv_store row (later option to rad0100)

## Description

rad0100 keeps the unfused chain for the DFlash2 drafter when its KV cache is E4M3 at head_dim 128, because the pinned fused rows at head_dim 128 serve bf16 and int8 only. A fused E4M3 head_dim-128 row in our own kernel library (libr3d-bc / libr4d-bc, both architectures, no upstream edit) would let the fold apply there, saving the launches the chain costs on every drafter layer.


## Steps

- [ ] 1. Measure what the chain costs for the drafter at fp8 KV (profile: launches and time a step) to see whether the row is worth building.
- [ ] 2. If worth it, write the row (own file, byte-identical to qkv_norm_rope + kv_store_fp8 as the 256-wide E4M3 row is) with a kbench A/B and an identity check.
- [ ] 3. Then relax rad0100's condition (or drop it); the bump guard in test_rad0100_dflash2_fold_kv_rows follows the row tables.


## Detailed Solution & Technical Design

Not built now: it needs an on-card measurement window. The guard test already reproduces the failure card-free, so a future row is picked up by it.


## Code Samples & Guidance



## Files

- libr3d-bc / libr4d-bc (own rows); `engines/radiance/patches/rad0100_dflash2_fold_kv_rows/`


## Validation

kbench A/B on both architectures; bit-identity against the chain; Gate E qwen27b-tp3-q8.


## Effort & Risk

Medium; risk is a kernel that is not faster than the chain, hence step 1 first.


## Standards

None beyond the planning standards.


## Acceptance Criteria

A measurement decides whether the row is built; if built, identical output and a faster drafter step.


## Notes

## Change Log

- 2026-12-07T05:08:33.938562+00:00 (created-by): Created by agent

Note (2026-12-09): rad0100 is archived at the 2.7.0 pin. Upstream now asks for the fused fold only on a bf16 or int8 cache, so an E4M3 head_dim-128 row would also need the drafter block to ask for it.
- 2026-12-12T13:56:26.908650+00:00 (state-transition): State: pending → deprecated
