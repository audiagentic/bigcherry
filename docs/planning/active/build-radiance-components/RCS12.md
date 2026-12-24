---
id: RCS12
order: 0
plan: build-radiance-components
state: pending
created-at: '2026-11-04T08:38:41.932631+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P2
work: S
---

# Remove the last model-shaped constants from the helper and serving code

## Description

Owner requirement: no model is built into the core. A new model is added by its container, manifest and layout.

The audit of 2026-11-04 found 55 places that broke this. A re-check against the code on 2026-12-24 (AEDT) shows that most are gone: replaced by the native helper, the typed manifest and the generic `libr2d-bc` rows. What is left is one real defect (a missing top-k is taken as 10), one policy with hand-picked numbers that no layout uses, and definitions that nothing but tests reads. The full list is under Detailed Solution. The original audit text is in this file's git history.

## Steps

One PR, no card needed. Implementer: codex-nck13, after the NCK24 bound. The lead agreed to remove the balance policy (step 2).

- [ ] 1. **No default top-k.** A container without `n_expert_used` is refused with a message that names the key. Today it is taken as 10 in `moe_remote_gpu.h` (`init`), `worker_shape.h` (`segment_shape`) and `serving.cpp` (helper budgets), and as 1 in `serving/experts.cpp` (`backend_accepts`). Do it once, in `container_shape`, and delete the four fallbacks. All MoE containers in the model store carry the key, so no layout changes.
- [ ] 2. **Remove the balance policy** (`placement.balance`, `balance_speeds_milli`) from `serving/experts.cpp`, `owner_map.cpp`, the manifest, `helper_profile.yaml` and `component.toml`. It costs experts with six fixed numbers measured on one model and with top-k 10 for every model. No layout sets it and its default is off.
- [ ] 3. **Delete dead definitions:** `kExpertWidth`, `kGateUpWidth` in `moe_lane_common.h`.
- [ ] 4. **Move test dimensions to a test header:** `kHidden`, `kTopK`, `kExperts`, `kMaxRoutes`, the three `kActivation*Bytes` and the three `*_slot_bytes()` functions without arguments leave `moe_remote_shm.h`. Name them as a fixture. Their only users after steps 1 and 2 are tests.
- [ ] 5. **Lab scripts:** delete `rad32-perf.sh`; `balance_score.py` goes with step 2.
- [ ] 6. **Guard:** delete the 13 C and D entries, and add `kTopK` and `kExperts` to its symbols. `kTopK` was missing there, which is why the fallbacks in step 1 were never listed.

## Detailed Solution & Technical Design

Re-check of the audit's findings, by reading the code at 6b4da3847:

| Findings | Subject | Now |
|---|---|---|
| MC-001 to 003 | Activation plane offsets from fixed widths | Fixed. Offsets come from the segment's layout. The old constants remain, unused outside tests (step 4) |
| MC-004, 005 | GEMV returned early above K = 2560 | Fixed. `libr2d-bc` picks the GEMV only when its workgroup memory fits the K, and the GEMM otherwise |
| MC-006, 007 | Route capacity as rows times 10 | Fixed. `layout_for` uses the real top-k |
| MC-008, 009 | Histogram for 512 experts | Fixed. The old observer patch is archived. The helper's fast sort is limited to 512 experts and is chosen only within that limit |
| MC-010, 011 | Top-k 10 when the container does not say | **Open**, step 1 |
| MC-012 to 014 | Fixed 640 and 384 slice widths | Fixed. Full-width experts; two dead constants remain (step 3) |
| MC-015, 024, 025 | Placement cost with fixed numbers | **Open**, step 2 |
| MC-016 to 019 | Layout names, cards and plugins in `serving.cpp` | Fixed by the typed manifest |
| MC-020, 021 | N-gram helper sizes | Gone. The n-gram helper is archived |
| MC-022, 023, 026 to 040 | Settings through environment variables, all-reduce cutover | Not read again one by one. No `getenv("R3_...")` is left in non-test component or patch code |

`libr3d-bc/nck_limits.h` also holds a top-k of 10. That one stays: it is a condition for choosing a kernel (`C_EQ`), so another model gets upstream's kernel.

The second part of the guard (made-up model shapes) exists: `moe_remote_topology_v26_test.cpp` runs {2048, 4, 256, 768, 32 layers} and {2560, 16, 1024, 3072, 64 layers} beside Flash-Next's shape.

```cpp
bool container_shape(const Container& f, MoeShape* s) {
    if (f.experts && !f.top_k) {
        fprintf(stderr, "bc: the container has routed experts but no n_expert_used (experts per token); convert it again\n");
        return false;
    }
    ...as today
}
```

Callers that already stop on `false` need no change. Check that each one does.

## Code Samples & Guidance



## Files

- `engines/radiance/components/serving/`: `experts.cpp`, `experts.h`, `serving.cpp`, `owner_map.cpp`, `v2/manifest.cpp`, `contract/serving.toml`
- `engines/radiance/components/moe-remote/`: `moe_remote_gpu.h`, `worker_shape.h`, `moe_lane_common.h`, `component.toml`, the tests that use the fixture
- `engines/radiance/components/kernel-shared/mailbox/moe_remote_shm.h`
- `engines/radiance/helper_profile.yaml`, `engines/radiance/model_constant_guard.toml`, `tools/lab/radiance/`

## Validation

- A synthetic container with experts and without `n_expert_used` is refused by the helper start, the budget calculation and `backend_accepts`. A dense container without it still opens.
- Component tests and `test_model_constants.py` pass. Putting one fallback back makes the guard fail.
- `bc-serve explain` prints the same helper budgets and owner map for every shipped layout before and after.

## Effort & Risk

Small. Changing the shared header rebuilds the engine patch and the helper together; the segment layout and its version do not change. Removing a manifest key is a breaking change for a private manifest that sets it, so the error must name the key.

## Standards

No hand-picked constants (derive from the container, layout and runtime); no compatibility shims or default-preserving parameters; fail closed; engine changes only as managed patches with thin calls; GEMM and kernel rewrites only as managed patches or bigcherry components; each fix migrates every caller in the same change.

## Acceptance Criteria

1. No C or D entry is left in `model_constant_guard.toml`, and `kTopK` is a guarded symbol.
2. A container that does not state its top-k is refused; nothing assumes a value.
3. No placement policy uses numbers fixed in the source.
4. Shipped layouts get the same budgets and owner maps as before.

Criteria taken over from RCS09, RCS13 and RAD19 are covered by the table above: shapes come from the container, the GEMV limit is checked before launch, and the fixed slice widths have no reader. A run of a model with an expert width above 2560 is dropped, because no such model is in the store.

## Notes

2026-12-24 (AEDT), bigcherry-3: re-checked against the code and cut down from L to S. By reading; nothing was built. The older notes below are history.

Source: model-constants audit 2026-11-04 (55 findings; report and findings.json kept in the work root, not in git). Plan ownership per the audit: RCS09 shape negotiation and per-kernel limits, RCS10 generic-model coverage, RSC05 layout and device resolution, RSC06 typed helper loader, RSC07 engine loader, RSC08 unified manifest and launch cutover, RSC03 calibrated resource plan, RAD19 performance experiments. These are assignments, not completed items.

2026-11-04: step 1 STATIC half done. tools/bigcherry/model_constants.py scans engines/radiance/components, patch payloads and tools/lab/radiance for model-shaped literals (2560, 640, 384, 160, 49, .rad paths) and the symbols the audit found them behind (kActivationBf16Bytes, kActivationQBytes, kLegacyIntermediate, kExpertWidth, kRankWidth, kHidden, kMaxRoutes); engines/radiance/model_constant_guard.toml classifies the 99 current hits (94 entries, A/B/C/D/E). C and D entries name an OPEN plan item as owner and become invalid when it completes, so fixing a finding means deleting its entry in the same change. tools/tests/core/test_model_constants.py runs it on the real tree and mutation-checks the checker on a synthetic tree. NOT done: the DYNAMIC half (Container/fake geometry and layout_for at Flash-Next plus two synthetic shapes, a C++ card-free test), the getenv(R3_*) and numeric 512/10 scans (declared settings are audited by the component gate; the bare numbers are too ambiguous to scan without dataflow), and steps 2-7 (the fixes).

CONSOLIDATION 2026-11-22 NATIVE-OWNERS: receiving RCS09,RCS13 These are uncompleted acceptance requirements, not new release/quality passes. Historical source plans remain available as superseded records. Keep legacy and blocked/no-route behavior fail closed; do not add parallel native control planes or tools.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 1 priority. Re-audit remaining C-class allowances by actual call path. v26 topology already exists; moe_lane_common.h kExpertWidth/kGateUpWidth have no other component references and old moe_remote_shm.h zero-arg byte-size helpers have no other component references; distinguish dead definitions/test fixtures from live consumers before rewriting. Use existing container/worker_bootstrap/v26 shape/worker_footprint/gemv_geometry and GPU-contract tests; prove two non-Flash-Next synthetic geometries and checked invalid counts/format paths only where coverage missing. No v27 or duplicate schema; remove/reclassify actual guard entries with source proof. Preserve actual native production helper cases; RAD19/RAD23 only remaining real capabilities.

2026-11-26 roadmap reconciliation at 165d6f724: Absorb residual RCS14 topology acceptance, not another v26 migration: preserve card-free topology/invalid count/overflow/offset/old version/ACK/plane isolation/exactly-once and non-Flash-Next geometry; verify no topology constants remain beyond typed representation/protocol limits; reuse existing v26 tests and proof. Preserve RCS14 independent representative TP1 two-helper and TP2 one-helper output/speed/KLD acceptance (existing matched evidence if applicable), actual TP3+remote only if enough physically separate cards; unsupported combinations refuse. RAD23 owns actual remaining supported role combinations, not hypothetical capacity. RCS14 historical Gates A–F retained. Also own VTP34 audit C01/C02/C10 model-derived shape, GEMV and heat, C18 shared model ownership/geometry and C20 dormant ngram model constants (if disabled, explicitly document scope/refusal, no new GPU ngram support); check C04/07/12/23/24 already-fixed against native cutover only when affected. VTP34 acceptance of data-only new model/topology preserved here and RSC11; archived audit remains source.

2026-11-30 owner-approved controlling format scope: Model-constant audit must not require positive qualification of retired Qwen block-FP8/MXFP4 trunks. Preserve generic shape checks, actual live execution guards and unsupported-format refusal; do not change true representation bounds for retained plain MXFP4 drafter or E4M3 storage/KV. MEN24/RCS27 own retirement and selected provider coverage.

2026-11-30 dependency reconciliation (RV4791): RHP01 now owns all surviving RHP08 coverage; no deprecated RHP02 transport/cutover prerequisite. Existing model-derived guard and v26 acceptance unchanged.

RUM19 extends existing guard to forbid new custom helper expert format switches, activation/layout/load/dispatch duplication or fixed model/plane/FP8 assumptions; guard actual native row/provider declaration and role capability instead. Existing guard and all model-constant findings remain. No duplicated parser or standalone registry.

2026-12-18: owns the category D exception for the hard-coded model container path in tools/lab/radiance/rad32-perf.sh (engines/radiance/model_constant_guard.toml), moved from MEN14 when #3172 deferred MEN14 (#3173). Remove it by reading the model from native model/layout identity, or prove the wrapper is retired; never downgrade or waive the entry.

2026-12-22 (AEDT): the 2026-11-12 generic-configuration audit (findings C01-C24, plan P0-P4) moved from the dense 27B plan folder to docs/archive/planning/generic-configuration-audit-20261112.md. Its status table was not re-verified; model constants it lists that are still in code belong to this item's allow-list.

## Execution staging (2026-11-13)

Historical 2026-11-13 order superseded by delivered v26 and RHP02 deprecation. Current order (2026-11-30): retain remaining RCS13 GEMV and RCS14 topology acceptance already transferred into RCS12; reuse existing card-free tests and representative affected hardware parity. RHP01 independently owns engine routing coverage and admitted-pass tail/MTP parity (including former RHP08); reuse rad0010 diagnostics and actual helper histogram without creating a new observer or replacing the live source. RHP16 owns policy eligibility. Do not schedule abandoned RHP02 slices A-D. Keep actual shared protocol/geometry dependencies and standard affected-path decode/prefill and KLD gates; no new v27 or duplicate collection.

## Change Log

- 2026-11-04T08:38:41.932631+00:00 (created-by): Created by agent
- 2026-11-04T08:39:20.421299+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261104_083930_a-plan-item-now-tracks-making_2415
- 2026-11-04T08:39:34.906520+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T22:37:02.085119+00:00 (updated-by): Updated: section:notes
- chg_20261104_223702_a-new-test-blocks-model-specif_4673
- 2026-11-04T22:37:06.168768+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-13T03:54:41.818055+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4511
- 2026-11-22T10:35:34.331357+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- RV4514
- 2026-11-22T10:47:24.514458+00:00 (updated-by): Updated: section:execution_staging_2026_11_13
- RV4519
- RV4677
- 2026-11-25T18:50:05.922467+00:00 (updated-by): Updated: section:notes
- 2026-11-25T19:01:49.205335+00:00 (updated-by): Updated: section:notes
- 2026-11-25T22:05:22.837890+00:00 (updated-by): Updated: section:execution_staging_2026_11_13
- RV4786
- 2026-11-30T00:20:14.312817+00:00 (updated-by): Updated: section:notes
- RV4791
- 2026-11-30T00:44:12.371505+00:00 (updated-by): Updated: section:execution_staging_2026_11_13, section:notes
- 2026-11-30T04:13:15.773300+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:08:28.331852+00:00 (updated-by): Updated: section:notes
- 2026-12-18T12:14:20.950709+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:35:37.194478+00:00 (updated-by): Updated: section:notes
