---
id: RWQ05
order: 5
plan: patching-radiance-wire-quality
state: superseded
created-at: '2026-10-15T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Qualify and promote wire precision only for measured collective benefit

## Description

**Merged into [RWQ01](../../active/patching-radiance-wire-quality/RWQ01.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

One wire candidate and qualification owner, absorbs RWQ02/03/06. RWQ01 owns current issued-site exact reference and attribution; ENG01 must establish exposed multi-rank transfer cost. Preserve independent Flash-Next and dense controls. WHT8 and selective precision are conditional alternatives, not required features. Existing exact path wins if no candidate passes. Use native graph/declared handles, RAD08 numerical methodology, RCS27 device oracle, MEN17/MEN24 release and native YAML; no new transport framework or calibration store.

## Steps

1. Consume current exact, WHT6 and per-family attribution from RWQ01; choose only an exposed candidate. 2. If justified, implement the smallest WHT8 or immutable protected-site selector experiment, following archived RWQ02/03 device and rank protocol contracts. 3. Prove independent byte/float oracle, shape/scratch and all-rank replay, failure and actual issue coverage before model scoring. 4. Use original RWQ05 matched ABBA and independent exact references, no promotion on synthetic metrics. 5. Use original RWQ06 wire-specific defaults, settings, regression and pin migration acceptance through current native YAML and MEN17/MEN24 release process. Record GO/NO-GO, exact stays if no winner.

## Detailed Solution & Technical Design

Use existing engine-specific profile and ab-benchmark plus engine_quality.py: quality traces are first-class gate, activation markers prove that candidate is reached. Profiles must describe only changed values; do not create a profile copied verbatim from defaults. For synthetic proxy use RWQ01 only as preparatory evidence. Keep code and environment hashes for all arms, including auxiliary R9700 helper enabled/disabled; cross-rank helper implementation itself has known independent quality sensitivity and must not be changed within a wire experiment. Freeze --tp-wire exact as Flash-Next production control. The existing measurement tools can score KL; the real CLI path must be checked on dev before automation. Keep raw logs in artifacts/RWQ05-*, compact receipts in docs/evidence/RWQ05.

## Code Samples & Guidance

Experiment axes: model × wire × context-depth × chunk × operation-family-policy × MTP × helper. To control combinatorial explosion: phase 1 exact/WHT6/WHT8 one representative depth; phase 2 isolate sensitive family; phase 3 run full ABBA only on survivors. Publish per-arm support matrix, not just winner.

## Files

tools/lab/radiance/wire-quality/ hardware wrapper only if existing ab-benchmark config cannot express it; engines/radiance/recipes.toml experiment profiles; tools/bigcherry/experiment/engine_quality.py only if engine-neutral quality metrics need extending; docs/evidence/RWQ05/; docs/archive/radiance/LAB_HISTORY.md after measurements.

## Validation

Checks: exact rerun KLD exactly zero on fixed build; exact post-op checker tests; verified chosen wires through log markers and device traces; rank-order consistency; speed separation; long-running serving stability. A/B campaign should fail on missing evidence rather than accepting no candidate activation. Report mean/median/p99/p99.9/max KL and top-1 both overall and by dataset.

## Effort & Risk

High GPU-time and confounding risk: helper remote results, MTP, quantised KV and native kernels can each change output. Enable one independent factor per A/B. KLD threshold is provisional; no invented results or unearned promotion.

## Standards

- Target Radiance 1.3.0 pinned at 89cee7ce414486c717aa2085c99e1f522e4c0ea6; no unpinned edits.
- Engine edits are explicit Radiance patch packages; gfx1100 kernels and settings belong to the libr3 component. Keep opt-ins OFF unless independently promoted with quality evidence.
- Use engine-specific recipes, source/build identities, runtime profiles containing only settings different from declared defaults, and existing bigcherry ab-benchmark/engine_quality evidence facilities. No second campaign or loader.
- Follow docs/reference/tooling/TOOLING.md, docs/reference/engines/radiance/RUNBOOK.md, patch mechanics, relevant device checker, and main-branch code review requirements.
- Changes must preserve both-rank numerical agreement, graph replay and no-P2P mapped-pinned-host protocol; fail closed on missing kernel support or disagreement.

## Acceptance Criteria

- Controlled complete hardware evidence for exact, WHT6 and every attempted candidate; full provenance.
- Flash-Next selected winner clears stated quality and speed gates; otherwise document exact as winner without forced adoption.
- 27B independent result prevents changing its production WHT6 policy based solely on Flash-Next.
- Scores, worst tails, MTP acceptance and link bytes shown together.

Transferred RWQ02: independent known packed vectors; 64 coefficients signed 8-bit plus BF16 scale =66 bytes, RNE and clamp, inverse and positive finite scale; actual locpack/scratch/alignment/slot and flag offsets checked, non-64 tails and 1/64/512/2048 rows, gaussian/heavy-tail/sparse/zero/mixed-scale and BF16 ties/poison. Both rank outputs match independent fp32 oracle within declared arithmetic tolerance, local bytes reread; all reached fused norm/quant, HC write, gather+HC and standalone forms, helper on/off and exact short/decode where required, graph replay/epoch and no added stream sync. No silent wire6 masquerade in production; named wire8 declaration and default off only after evidence. Archived RWQ02 full contract binding for attempted candidate.

Transferred RWQ03: actual declared/issued semantic site inventory, current layer/phase/row/width/role metadata incl draft/vision/embedding, exact mandated protected/unsupported and disjoint embedding; family ablation before layer override. Immutable validated policy, conflicting/unknown rules rejected, identical rank hash before handshake, only supported handles and scratch, one reduction with correct post-op, exact unfused fallback when fused shape unavailable and measured cost. Cover all actual layers and M1/2/4/8/64/512/1024/2048/4096, helper on/off, graph replay and invalid rule/rank mismatch. No per-token rank-local choice or double/omitted reduction. Archived RWQ03 full contract retained.

Transferred RWQ06: distinct wire-specific default/activation and regression tests; native YAML and declared contract, explicit engine/plugin/pin/recipe identity, isolated experiment, no redundant defaults or opaque aliases. Pinned-source anchor/idempotence and compile, device poison, rank mismatch refuse before spin, graph replay, both models with/without draft and native attention, unchanged exact and existing dense WHT6 unless separately qualified. Current pin migration reverify layout/body and oracle, docs/receipts and clean-main build/serve via MEN17/MEN24. Historical RWQ05 Flash-Next proposed limits unchanged (mean <=0.005, top1 >=99%, PPL within 0.5%, p99 <=0.05, review worst tails, >=3% repeated prefill; owner approval), independent dense gate. If no candidate survives, document exact winner and stop. RWQ04 deprecated unless real outlier evidence; no mandatory residual packet.

## Notes

Depends RWQ01 baseline and RWQ02 candidate, plus RWQ03 if selective policies are tested; monitor device reserve and host scratch memory. Do not equate model's original BF16-to-4bit publisher KL with wire transport KL.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE into RWQ02 qualification" was NOT applied; this item stays open. Why: docs/planning/active/patching-radiance-wire-quality/RWQ05.md:16-32,45-61 requires a standalone multi-arm, multi-model, MTP/KLD/top-1/PCIe/ABBA and worst-tail hardware qualification protocol. docs/planning/active/patching-radiance-wire-quality/RWQ02.md:42-61 defers full-model acceptance to RWQ05, and docs/planning/active/patching-radiance-wire-quality/RWQ06.md:16-25 makes promotion contingent on RWQ05; merging RWQ05 into codec implementation reverses those explicit dependencies. Active items that reference this one: RWQ01, RWQ02, RWQ03, RWQ04, RWQ06. Retain RWQ05 as the independent fail-closed hardware quality and performance gate for all wire candidates.

2026-11-30 RV4857: RWQ02/03/06 superseded here, all candidate-specific contracts and old design retained in archives. RWQ01 exact/actual issue and ENG01 exposure gate first. Current native YAML/INT8/HC, current pin replaces historical v1.3 anchors. WHT8 not found in production recipe; no new implementation or hardware pass. Original quality/performance criteria remain binding for attempted candidates.

Historical original scope before consolidation (not execution instructions):


No codec change is good merely because CPU rel-L2 falls. Qualification must directly measure model logits KL, top-1, PPL, decode acceptance and dev throughput, with common frozen configurations. The current WHT6 failure is a 0.0746 mean KL / 87.18% top-1 Flash-Next self-reference result over 42,761 positions; expected prefill upside over exact on Flash-Next is only about 5-6%, not 27B's 38%.

### Original Steps

1. Preregister reference and candidates: exact (A), WHT6 (B), WHT8 (C), policy-mixed family/layer variants (D), optionally residual (E) only if device-correct. All same .rad, same model load, same serving flags aside from wire settings; use pinned source and explicit release identity. On same model repeat A/A for deterministic floor.
2. Record 42,761-position reference corpus IDs and token position masks, plus held-out code, tool calls and long-context transcripts. Use identical raw tokens and scoring positions; log stable per-position KL, percentiles, top-1, PPL, decoded greedy divergence, number of positions changed, and max tail. Never mix model-weight KL from BF16 with runtime wire KL.
3. Prefill: 2.6K, 7.2K, 24K+ where model fits; batch/chunk widths 64,512,1024,2048,4096; separate no-MTP and MTP3 256-token greedy decode, MTP acceptance, context depths 8K/32K/long configured; multiple prompts including sparse/outlier-rich. Test Flash-Next and 27B separately and stratify by operation families.
4. Paired ABBA/BAAB, >=3 complete pairs after warmup on same GPU reservation; collect median and spread of prefill tok/s, per fused collective latency and payload, actual active GPU utilization, memory use, host pinned scratch, stream stalls and device errors. Do not combine profiled sync timing with unprofiled throughput. Record GPU clock and contention checks.
5. Candidate initial adoption gate (owner may tighten, do not silently weaken): Flash-Next mean KL <=0.005 relative to exact-wire reference; top-1 >=99%; PPL within ±0.5%; p99 KL <=0.05 with p99.9 and worst tail reviewed; >=3% repeated prefill throughput over exact with no material decode/MTP regression. Also compare per-corpus categories, not only aggregate. If a numerically safer mode yields no speedup, default remains exact. 27B has independent gates.
6. Compare speed against payload ceiling: WHT8 wire payload is 51.5625% exact and 1.32x WHT6; because both per-op compute and transport matter, measured speed may be lower/higher than byte-only expectations. Inspect whether fused post-ops lose dispatch coverage on exact fallback.

### Original Detailed Solution & Technical Design

Use existing engine-specific profile and ab-benchmark plus engine_quality.py: quality traces are first-class gate, activation markers prove that candidate is reached. Profiles must describe only changed values; do not create a profile copied verbatim from defaults. For synthetic proxy use RWQ01 only as preparatory evidence. Keep code and environment hashes for all arms, including auxiliary R9700 helper enabled/disabled; cross-rank helper implementation itself has known independent quality sensitivity and must not be changed within a wire experiment. Freeze --tp-wire exact as Flash-Next production control. The existing measurement tools can score KL; the real CLI path must be checked on dev before automation. Keep raw logs in artifacts/RWQ05-*, compact receipts in docs/evidence/RWQ05.

### Original Code Samples & Guidance

Experiment axes: model × wire × context-depth × chunk × operation-family-policy × MTP × helper. To control combinatorial explosion: phase 1 exact/WHT6/WHT8 one representative depth; phase 2 isolate sensitive family; phase 3 run full ABBA only on survivors. Publish per-arm support matrix, not just winner.

### Original Files

tools/lab/radiance/wire-quality/ hardware wrapper only if existing ab-benchmark config cannot express it; engines/radiance/recipes.toml experiment profiles; tools/bigcherry/experiment/engine_quality.py only if engine-neutral quality metrics need extending; docs/evidence/RWQ05/; docs/archive/radiance/LAB_HISTORY.md after measurements.

### Original Validation

Checks: exact rerun KLD exactly zero on fixed build; exact post-op checker tests; verified chosen wires through log markers and device traces; rank-order consistency; speed separation; long-running serving stability. A/B campaign should fail on missing evidence rather than accepting no candidate activation. Report mean/median/p99/p99.9/max KL and top-1 both overall and by dataset.

### Original Effort & Risk

High GPU-time and confounding risk: helper remote results, MTP, quantised KV and native kernels can each change output. Enable one independent factor per A/B. KLD threshold is provisional; no invented results or unearned promotion.

### Original Standards

- Target Radiance 1.3.0 pinned at 89cee7ce414486c717aa2085c99e1f522e4c0ea6; no unpinned edits.
- Engine edits are explicit Radiance patch packages; gfx1100 kernels and settings belong to the libr3 component. Keep opt-ins OFF unless independently promoted with quality evidence.
- Use engine-specific recipes, source/build identities, runtime profiles containing only settings different from declared defaults, and existing bigcherry ab-benchmark/engine_quality evidence facilities. No second campaign or loader.
- Follow docs/reference/tooling/TOOLING.md, docs/reference/engines/radiance/RUNBOOK.md, patch mechanics, relevant device checker, and main-branch code review requirements.
- Changes must preserve both-rank numerical agreement, graph replay and no-P2P mapped-pinned-host protocol; fail closed on missing kernel support or disagreement.

### Original Acceptance Criteria

- Controlled complete hardware evidence for exact, WHT6 and every attempted candidate; full provenance.
- Flash-Next selected winner clears stated quality and speed gates; otherwise document exact as winner without forced adoption.
- 27B independent result prevents changing its production WHT6 policy based solely on Flash-Next.
- Scores, worst tails, MTP acceptance and link bytes shown together.

2026-11-30 RV4874: Reopen only RWQ01 measured opportunity, exact default and original device/quality/promotion gates retained. No existing-mode qualification deferred.

## Change Log

- 2026-10-15T00:00:00+00:00 (created-by): Initial plan; unimplemented GPU work remains pending.
- 2026-11-04T04:25:41.110100+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4857
- 2026-11-30T03:48:46.416532+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T03:48:54.193753+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T03:49:01.877236+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T03:49:09.649833+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T03:49:16.705473+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:56:32.514589+00:00 (updated-by): Updated: section:notes
- RV4874
- 2026-11-30T04:18:15.516126+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:24:03.166977+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:18.425516+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:20.248983+00:00 (state-transition): State: pending → superseded
