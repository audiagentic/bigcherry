---
id: LTX03
order: 3
plan: build-radiance-ltx25-tp3
state: deferred
created-at: '2026-11-22T03:06:36.091610+00:00'
breadth: ''
skill: advanced
created-by: planning-audit
priority: P0
work: L
---

# LTX native model graph: issued attention parity and full DiT viability

## Description

Absorbs LTX02 as the mandatory first issued-model oracle gate. Reuse existing rad0060 and native graph/collectives; diagnostic only until LTX04. RUM14 owns resident weights and RUM15 numerical scale semantics. Complete one narrow self-attention path before extending all 48 blocks; select further implementation on measured benefit against fastest feasible TP1. Current approved pin and actual supported model, not the historical 2.2 ABI44 assumption.

## Steps

1. Reconcile rad0060 on approved pin and reuse existing checkpoint-backed native C06 issue tests, RUM14 loader and RUM15 reference; close first narrow TP1 captured activation and failure gate. 2. Measure remaining viable compact Q/K norm or real capacity need against strongest feasible TP1; preserve negative result and stop if no benefit. 3. Only if justified, complete all six native attention forms, 48 blocks, FFN, modulation, residual and guidance ordering, actual full-depth issued graph and TP1 parity. 4. Pass exact graph and fault receipts to LTX04, then LTX05 independent installed clip acceptance. Independent full-pass alternative needs separate cross-device quality proof.

Three distinct gates: LTX03 issued graph/TP1 parity, then LTX04 opt-in pre-admitted native Engine serving, identical collective guidance order, leader-owned output, clean cancel/restart, then LTX05 matched strongest TP1 vs TP3 video/audio quality and latency. Preserve 121-frame installed qualification, exact pin/ABI/plugin/recipe/model/seed/power identities, rollback, no promotion without approved quality and >=20% whole-video gain or explicit NO-GO. Existing TP1 stays default. Outside current LLM speed work.

## Detailed Solution & Technical Design

No new model scheduler, TP-group/collective scheduler, patch loader or DSO API. RUM06 exclusively owns shared runtime sequencing mechanics. The normal LTX DiT loop remains the only step owner; take rank-local operands and explicit global head offsets once. Use native `all_reduce` across the existing TP group, not device P2P assumptions.

## Code Samples & Guidance

```text
main + pinned Radiance 2.2/ABI44 -> existing rad0060 + native CTest
-> narrow model-backed issue -> AQL three-rank numerical proof
-> safe owner/conditioning acceptance -> measured release decision
```

Reuse the exact current source-managed extension and existing tests; no side-path implementation of graph, device collective, kernel discovery, model parsing or config. All GPU jobs require an acquired lease, real build/source identity and exclusive card ownership. The first failing native/assertion test is required before editing a production path.

## Files

- `engines/radiance/patches/rad0060_ltx2_tp3_linear_declare/patch.py and src/attn_*.inc`
- `arch/ltx2/ltx2.cpp (patched target only; never edit vendor mirror directly)`
- `tools/lab/radiance/ltx-tp3/native-c01-gate/`
- `tools/lab/radiance/ltx-tp3/ltx_tp3_numerical_test.cpp`

## Validation

Every block x attention kind x legal split source-backed declaration, + actual native issue runs for self/text/cross-modal, FFN, residual and 48-block mixed schedule; TP1 vs TP3 intermediate oracle; owner and deadlock fault injection.

## Effort & Risk

**P0, L.** High: cross-modal Q/K asymmetry, oversized collective transfers, rank-conditional graph drift. Keep PR slices bounded and evidence-specific.

## Standards

BigCherry `docs/reference/agents/WORKFLOW.md`, patch and tooling dispositions, stable exact native ABI, source/weight identity, tests before production code, measured proof before speedup claims. No host paths, hand-picked model constants, new config/parser, shims or duplicate path. Planning/ledger state is MCP-owned.

## Acceptance Criteria

All six attention variants, FFN and residual updates use a single existing DiT loop and exact TP3 collectives, zero duplicate/missing heads, no per-rank bias duplication, correct all-head RMS before RoPE; full 48-block issued trace compares within approved numeric gates and stops cleanly.

Transferred LTX02: actual checkpoint weights AND captured TP1 activations, complete video/audio Q/K global RMS with full-width 4096/2048 gains, exact ordered all-reduce, local RoPE/attention and once-only post-reduction bias; compare approved numerical tolerance on all ranks. Real RadBuilder/RadCtx/AQL and RUM14 native resident loader, remove temporary test-only gather/staging only after equivalent proof. 1/16/64 rows, both 8/8/16 and 12/12/8 maps, reversed physical ordinal, duplicate/missing device, missing kernel/gain, abandoned rank, native timeout/cancel/drain and owner-tagged error tests. Preserve RUM15 independent F32 scale oracle; never change libref rounding to hide error. Existing same-order stable outputs and 64-row reversed-order 0.01466-0.01946% relL2 mismatch are not approved TP1 parity. Separate timing for fill/cast/RMS/transfer/GEMM/attention/output; no new communication path.

Viability screen before broad TP3 implementation: reuse existing 1728 host declarations, 13 CTests and issued block0 evidence; do not repeat solely for provenance. 2048 rows gfx1201 TP1 6.7ms, gfx1100 13.1ms, exact TP3 30.8ms/default or 21.3ms/best tested. WHT6 TP2 numerical error higher and remains unqualified. Only compact per-row Q/K statistics or actual required capacity justify next native graph slice; prove same TP1 numerical semantics and measured benefit before removing replaced full-width graph. If no credible gain/capacity need, record no-go and retain TP1/refusal. Independent full-pass placement is alternative only: 1.747x/1.575x lab makespan, same-device bitwise pass but cross-device mismatch; preserve separate quality and capacity gates, no conflation with TP3. LTX04 safe native serving and LTX05 installed acceptance remain independent.

Applicable source acceptance and validation remain binding in LTX04 LTX05; no pass claimed.

## Notes

C06 currently tests only video/audio self-attention declaration; no cross-modal production path is activated. Reuse the **same** native DiT/attention call sites; once LTX02 has executable parity, delete redundant provisional geometry/state in the same reviewed slice, with lines/concepts deleted and runtime cost measured. Do not create an alternate LTX scheduler.

References: `docs/design/ltx25-iq8r-tp3.md`, `docs/design/ltx25-tp3-component-test-ladder.md`, `docs/evidence/2026-11-22-ltx25-c08-aql-mixed-collective/README.md`, PR #1262. This is now an authoritative pending plan item, registered through Planning MCP. Historical evidence remains at its original path.

**Original plan design and scope evidence:** `docs/evidence/ltx25-plan-registration/LTX03.md`. Registered by the canonical Planning MCP via AUDiaGentic. Historical C milestones are not separate plan IDs.

2026-11-22 LTX03 first executable full-depth declaration slice (PR #1396, commit 5902eaa6c): extended the existing C06 model-backed native Attn::declare/Builder test across 48 DiT blocks, video/audio self-attention, both legal head maps (8/8/16 and 12/12/8), and three ranks; 576 real-model declarations passed. Single-worker low-priority host build and all 11/11 CTests pass. Evidence: docs/evidence/2026-11-22-ltx03-all-block-native-self-attention/README.md. This is declaration coverage only, NOT full six-kind issue or TP1 parity. Next owned LTX03 gates: model-backed text/cross-modal Q/KV declarations with head/row geometry, FFN/modulation/residual, full 48-block issue trace. RUM14 owns one production-native resident loader; LTX02 owns captured TP1 activation parity; retain production TP3 refusal.

2026-11-22 next implementation blocker confirmed from the pinned LTX2 source: arch/ltx2/ltx2.cpp attn_declare (near line 1225) deliberately rejects every TP3 non-self attention with the tp && !self guard, and currently requires rows_q==rows_k and qdim==kvdim==odim==H*hd. Production's 48-block declarations include attn2, audio_attn2, a2v and v2a as non-self, with separate Q and KV sources and potentially unequal query/key rows (near lines 1749-1764). LTX03 next RED gate is one source-backed non-self native declaration per variant/split, validating distinct K/V shard, all-head Q/K normalization, exact output reduce and single BF16 bias. Implement by generalizing the existing attn_declare/Act/Lin path in rad0060, not adding another attention engine. Source-level blocker; no GPU execution claimed.

2026-11-22: LTX03 text cross-attention declaration slice (branch agent/ltx03-cross-attention): all 48 real-model DiT blocks, video/audio attn2, both 8/8/16 and 12/12/8 head maps and 3 ranks = 576 native declarations with distinct one-bank Q and two-bank KV; 4 query rows versus 2 KV rows, exact Q/K reduction and deferred once-only output bias; negative unquantized KV rejected. Pinned Radiance 2.2 rad0060 replay: 23 source-anchored edits, byte-identical source and idempotent. Native host suite 12/12 passed; patch tests 3 passed, 1 optional skip. Evidence docs/evidence/2026-11-22-ltx03-text-cross-attention/README.md. This is declaration only, NOT actual three-rank text-cross GPU issue or TP1 parity. Remaining LTX03: a2v/v2a unequal channel widths, FFN/residual and full 48-block mixed GPU issue. RUM14 loader and LTX02 TP1 parity remain separate prerequisites; TP3 serving remains refused.

2026-11-22: Follow-on LTX03 a2v/v2a cross-modal declaration slice: the same native real-checkpoint builder handles model-derived unequal qdim/kvdim/odim, full-shard source K group alignment, native one-bank Q and two-bank KV, global Q/K normalization and RoPE for all 48 blocks, two legal head splits and 3 ranks. 576 more declarations, bringing self/text/cross-modal across all 6 attention kinds to 1,728 declarations. Red source refusal of unequal dimensions, green native host 13/13 CTests. Pinned Radiance 2.2 source-managed patch replay 23 edits, idempotent and byte-identical. Evidence: docs/evidence/2026-11-22-ltx03-cross-modal-attention/README.md. NOT actual GPU operation issue, FFN, full 48-block mixed run or TP1 parity; RUM14 production weight loader and LTX02 TP1 parity still open; LTX04 serving refusal retained.

2026-11-30 RV4883: LTX02 superseded here, first narrow issued-model acceptance remains binding in original archive. Earlier six-kind declaration blockers superseded by 1728 host declarations. Issued block0 and pass-placement receipts are real diagnostics, not full TP3 or prompt-conditioned generation. rad0060 still diagnostic-only; exact current-pin reconciliation required. Keep full original LTX03 six-kind/48-block, FFN, modulation and residual requirements for any viable TP3 implementation.

Original scope before consolidation (historical):


Extend the single proven LTX native TP3 architecture path to all self, text and cross-modal attention, FFN and modulation operations across 48 DiT blocks, preserving model-specific rank/head ownership while consuming the RUM06-owned collective scheduler and lifetime.

**Existing engineering gap coverage:** Remaining LT3-06 plus cross-modal and FFN work from LT3-03/04/05. **Dependencies:** LTX02 accepted on both modalities.

### Original Steps

- 1. Enumerate actual six attention kinds at every DiT block: video self, audio self, video-to-text, audio-to-text, video-to-audio and audio-to-video. Check fused KV Q sources, head dimension, real weight/gain/bias geometry for each; use the same C01Slice/Geom authority.
- 2. Reuse `ltx2::Attn::declare`, `attn_core` and `Lin::declare/step` with one explicit owner view, not copied per-attention implementations; add only missing typed differences for cross-modal Q vs KV and data-length mismatch.
- 3. Make output projections, FFN-down and other row-parallel operations use existing exact reduction and once-only bias with replicated residual/modulation; replicate small BF16 gates when cheaper than a new shard loader.
- 4. Verify the **LTX-emitted operation order** for each conditional/pass variant, including STG block 28, zero tokens and uneven audio/video rows; consume RUM06's existing cancellation/fault/drain contract and report any missing generic behavior to RUM06 instead of implementing a new one. Fail before issue on unsupported K group boundaries.
- 5. Build source-backed tests using the real model for every block/kind, then issue representative one-block multi-modal and entire 48-block traces under a lease. Require TP1 intermediate equality / quality constraints prior to adding serving entrypoint.

2026-12-18: Three distinct gates: LTX03 issued graph/TP1 parity, then LTX04 opt-in pre-admitted native Engine serving, identical collective guidance order, leader-owned output, clean cancel/restart, then LTX05 matched strongest TP1 vs TP3 video/audio quality and latency. Preserve 121-frame installed qualification, exact pin/ABI/plugin/recipe/model/seed/power identities, rollback, no promotion without approved quality and >=20% whole-video gain or explicit NO-GO. Existing TP1 stays default. Outside current LLM speed work.

2026-12-19 DEFERRED (owner approved). Resume only for a model or resolution that does not fit one card: TP3 is slower than TP1 in this item's own screen. Before the bump, consider archiving rad0060 unchanged.

## Change Log

- 2026-11-22T03:06:36.091610+00:00 (created-by): Created by planning-audit
- 2026-11-22T03:13:28.884198+00:00 (updated-by): Updated: section:notes
- 2026-11-22T12:39:29.662317+00:00 (updated-by): Updated: section:notes
- 2026-11-22T12:40:04.410369+00:00 (updated-by): Updated: section:notes
- 2026-11-22T13:15:18.299216+00:00 (updated-by): Updated: section:notes
- 2026-11-22T13:25:20.151741+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4883
- 2026-11-30T04:56:31.228194+00:00 (updated-by): Updated: section:title, section:description
- 2026-11-30T04:56:38.871552+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:56:46.356358+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:56:54.125208+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:04:04.223709+00:00 (updated-by): Updated: section:steps
- 2026-11-30T05:04:27.105515+00:00 (updated-by): Updated: section:notes
- RV9838
- 2026-12-18T08:53:51.674383+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-19T07:41:23.443351+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:33:57.623261+00:00 (state-transition): State: pending → deferred
