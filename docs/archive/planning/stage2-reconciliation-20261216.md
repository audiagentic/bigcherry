# Plan reconciliation, stage 2 report (2026-12-16)

Scope decision (2026-12-16): only plans that touch Flash-Next or Qwen4 speed or serving were dispositioned. Every other active item is **kept, unchanged, outside the speed programme**; none was closed on thin evidence, and the owner can pull any group into scope later. Items dispositioned in stage 1 and 2 are listed after the table.

## Kept, unchanged (items still active after this report)

| plan | active items | disposition |
|---|---|---|
| build-ci-speed | 2: BU01, BU02 | kept, unchanged, outside the speed programme |
| build-host-kernel | 4: BHK01, BHK02, BHK03, BHK04 | kept, unchanged, outside the speed programme |
| build-radiance-components | 4: RCS08, RCS12, RCS27, RCS30 | kept, unchanged, outside the speed programme |
| build-radiance-ltx25-tp3 | 3: LTX03, LTX04, LTX05 | kept, unchanged, outside the speed programme |
| build-release-ledger | 1: BRL01 | kept, unchanged, outside the speed programme |
| build-reusable-build-campaign | 3: BRBC01, BRBC03, BRBC05 | kept, unchanged, outside the speed programme |
| build-rocm-vulkan-provider | 2: BRVP05, BRVP06 | kept, unchanged, outside the speed programme |
| build-run-cleanup | 4: BRC02, BRC03, BRC05, BRC06 | kept, unchanged, outside the speed programme |
| patching-ec-contracts | 1: PEC02 | kept, unchanged, outside the speed programme |
| patching-fused-kernel-equivalence | 1: FKE01 | kept, unchanged, outside the speed programme |
| patching-patch-system | 1: PA49 | kept, unchanged, outside the speed programme |
| patching-radiance-heat-placement | 6: RHP01, RHP09, RHP11, RHP15, RHP26, RHP27 | in the speed programme: RHP26 carries a programme note; others unchanged |
| patching-radiance-rdna3 | 6: RAD08, RAD10, RAD23, RAD41, RAD43, RAD46 | kept, unchanged, outside the speed programme |
| patching-radiance-upstream | 8: RUM14, RUM22, RUM23, RUM26, RUM31, RUM32, RUM36, RUM42 | maintenance slice (RUM26/32/42); others unchanged |
| patching-reusable-build-campaign | 3: PRBC01, PRBC02, PRBC03 | kept, unchanged, outside the speed programme |
| patching-validation-package-standard | 2: PVPS01, PVPS15 | kept, unchanged, outside the speed programme |
| radiance-releases | 2: REL03, REL04 | kept, unchanged, outside the speed programme |
| run-campaign-durability | 6: RCD02, RCD03, RCD07, RCD10, RCD11, RCD12 | kept, unchanged, outside the speed programme |
| run-dense-27b-virtual-tp | 9: GENERIC-CONFIG-AUDIT, VTP36, VTP37, VTP38, VTP40, VTP55, VTP57, VTP60, VTP64 | kept, unchanged, outside the speed programme |
| run-kernel-ab | 3: KAB01, KAB06, KAB08 | kept, unchanged, outside the speed programme |
| run-measurement-records | 3: MRC08, MRC09, MRC10 | kept, unchanged, outside the speed programme |
| run-multi-engine | 4: MEN05, MEN14, MEN17, MEN24 | kept, unchanged, outside the speed programme |
| run-power-efficiency | 4: PWR12, PWR16, PWR17, PWR19 | kept, unchanged, outside the speed programme |
| run-radiance-host-link | 1: HL02 | kept, unchanged, outside the speed programme |
| run-serving-configuration | 8: RSC13, RSC20, RSC24, RSC27, RSC28, RSC31, RSC32, RSC34 | RSC34 rewritten (Qwen4 IQ8R config shipped); RSC13/20/24/27/28/31/32 kept, outside the speed programme |
| run-workspace-lifecycle | 7: WSL01, WSL02, WSL03, WSL07, WSL08, WSL09, WSL10 | kept, unchanged, outside the speed programme |
| run-xtx27-prefill | 1: XDP11 | kept, unchanged, outside the speed programme |
| tuning-hip-autotune | 9: THA15, THA16, THA17, THA18, THA26, THA29, THA30, THA33, THA34 | kept, unchanged, outside the speed programme |
| tuning-radiance-engine | 4: ENG01, ENG02, ENG04, ENG18 | in the speed programme: ENG01/ENG02 carry programme notes, ENG04/ENG18 unchanged |
| tuning-rocm-vulkan-provider | 12: TRVP01, TRVP02, TRVP03, TRVP04, TRVP05, TRVP06, TRVP07, TRVP08, TRVP09, TRVP10, TRVP11, TRVP13 | kept, unchanged, outside the speed programme |

Total active items listed: 124.

## Dispositioned in this reconciliation

- Stage 1 (#2958, #2959): Radiance plans reconciled; patch-reduction review and prefill findings recorded.
- Stage 2 first pass (#2960): 46 llama.cpp and DeepSeek items superseded by owner direction (no llama.cpp work since 2026-12-05; DeepSeek deprioritised).
- #2973: RSC35 superseded (native Qwen4 support replaced the bridge); RSC34 rewritten.
- This change: ENG20 completed (Qwen4 depth: only 3 or 7 plan; 7 loses four of six prompts; depth 4 does not plan on IQ8R); RSC34 updated with the shipped config; programme notes on ENG01, ENG02 and RHP26.

No new plan item was opened. Proposed items (prefill measurements; Qwen4 tp2 collective) are in docs/design/radiance-speed-slices-20261216.md and wait for the owner.

## Not exercised

The kept items were read at the title and first-paragraph level for programme relevance only; none was checked against main for completion. A later pass can do that group by group.
