---
id: BRL02
order: 0
plan: build-release-ledger
state: pending
created-at: '2026-12-30T09:09:07.946031+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Preserve release history and define evidence requirements by evidence type

## Description

Extend BRL01 without rewriting history. Use Glimmer edbb96757 as the reference snapshot for the ledger and evidence inventories. Apply new requirements prospectively.

## Steps

1. [ ] Glimmer B1 and R-REL-3. Explain the frozen baseline and individual event files in docs/releases/README.md. Test the combined reader for mixed history, duplicate identities, legacy IDs and conflicting records. Preserve the Radiance public summary path. Defer changing the parked llama.cpp consumer until reactivation.
2. [ ] R-REL-1 and R-CI-14 are one issue. Compare b10362 with the matching unit fixture and index. Propose a documented correction or exclusion from trusted evidence. Preserve historical data pending owner decision. Ensure fixtures publish only to temporary stores.
3. [ ] R-REL-2 and R-REL-5. Inventory unresolved commit, tag and snapshot links. Label unresolved provenance explicitly. Repair relative links at generation time and check representative output. Never substitute an unverified revision.
4. [ ] Glimmer M1. Classify narrative investigations, static checks, hardware measurements, retained payloads and release acceptance. Require scope, revision and limitations for prose, reproducible steps for checks, structured provenance for new hardware runs and checksums for retained payloads. Reuse existing patch validation and provenance schemas.
5. [ ] Design a new-bundle check with fixtures for each class. Separate historical omissions from new failures. Document how to handle unknown provenance without inventing it.
6. [ ] Align the Claude slice skill with WORKFLOW.md for both planning and per-event ledger writes in the task worktree. Verify the supported combined reader before adding any reader. Document status semantics before considering promotion. Preserve the parked consumer decision in step 1.
7. [ ] Record a linked correction to chg_20261230_045323_qwen4-now-runs-on-three-cards_9442. RSC69 shipped 1,048,576 tokens with scaling disabled. The proposed 2,097,152 with yarn:2 was not qualified. Preserve the original event and the owner's test decision.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`docs/releases/README.md`, `docs/evidence/README.md`, `releases/{index,b10362}.json`, `tools/bigcherry/{release/records,release/notes,patch/docs,core/provenance}.py`, `tools/tests/release/`.

`.claude/skills/bigcherry-slice-workflow/SKILL.md`, `docs/releases/events/`, `RSC69.md` and the production Qwen4 layout.

## Validation

At edbb96757 expect 1,638 baseline rows plus 1,456 event files less one overlap, giving 3,093 distinct events including 21 generated legacy IDs. Compare by identity and content. Exercise missing and invalid metadata and checksums in temporary bundles. Verify a fresh release snapshot resolves links.

Read the original and correction together at a fixed revision. Compare the effective summary with the layout. Check that skill guidance targets the selected task worktree.

## Effort & Risk



## Standards



## Acceptance Criteria

The combined history loses no events. No source file is regenerated from only one store. The synthetic record has a documented disposition. The evidence policy distinguishes Markdown-only directories from payload-bearing runs and gives actionable errors for new submissions.

The recorded correction preserves history and agrees with production. No skill directs an append to the frozen ledger or a primary checkout edit.

## Notes

At review time 285 of 536 evidence directories held only Markdown. Seven had all three named files. This is a file inventory, not a compliance rate. Preserve the original baseline and existing evidence. No archival, deletion or history rewrite.

## Change Log

- 2026-12-30T09:09:07.946031+00:00 (created-by): Created by agent

## Reviews

- RV9909
- 2026-12-30T11:46:59.856404+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
