---
id: BRL02
order: 0
plan: build-release-ledger
state: completed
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

1. [x] Glimmer B1 and R-REL-3. Done: docs/releases/README.md explains the frozen baseline and the event files; tools/tests/release/test_ledger_history.py covers mixed history, duplicates, legacy ids and conflicts against the ledger component's reader. llama.cpp excluded.
2. [x] Done: the release tests (980 on 3 January 2027) leave the tracked store unchanged. Historical llama.cpp records unchanged; b10362 excluded.
3. [x] R-REL-2 and R-REL-5. Done: generated snapshots rewrite relative links to resolve from releases/; inventory in releases/README.md. v1.14.0 has unresolved provenance. Old snapshots are not rewritten.
4. [x] Glimmer M1. Done: classes and what each needs in docs/evidence/README.md; schema 2 provenance is validated with core/provenance.
5. [x] Done: tools/docs/check_evidence.py with fixtures (tools/tests/release/test_evidence_bundles.py). Bundles dated up to 3 January 2027 are not judged. Unknown provenance is stated as provenance_unknown.
6. [x] Done: the slice skill follows WORKFLOW.md; status semantics documented. No new reader.
7. [x] Done: correction event recorded; the original is unchanged.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`docs/releases/README.md`, `docs/evidence/README.md`, `releases/index.json`, `tools/bigcherry/{release/records,release/notes,patch/docs,core/provenance}.py`, `tools/tests/release/`.

`.claude/skills/bigcherry-slice-workflow/SKILL.md`, `docs/releases/events/`, `RSC69.md` and the production Qwen4 layout.

## Validation

At edbb96757 expect 1,638 baseline rows plus 1,456 event files less one overlap, giving 3,093 distinct events including 21 generated legacy IDs. Compare by identity and content. Exercise missing and invalid metadata and checksums in temporary bundles. Verify a fresh release snapshot resolves links.

Read the original and correction together at a fixed revision. Compare the effective summary with the layout. Check that skill guidance targets the selected task worktree.

## Effort & Risk



## Standards



## Acceptance Criteria

The combined history loses no events. No source file is regenerated from only one store. Release fixtures leave the tracked store unchanged. The evidence policy distinguishes Markdown-only directories from payload-bearing runs and gives actionable errors for new submissions.

The recorded correction preserves history and agrees with production. No skill directs an append to the frozen ledger or a primary checkout edit.

## Notes

At review time 285 of 536 evidence directories held only Markdown. Seven had all three named files. This is a file inventory, not a compliance rate. Preserve the original baseline and existing evidence. No archival, deletion or history rewrite.

## Change Log

- 2026-12-30T09:09:07.946031+00:00 (created-by): Created by agent

## Reviews

- RV9909
- 2026-12-30T11:46:59.856404+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2026-12-30T11:51:31.126348+00:00 (updated-by): Updated: section:steps, section:files, section:acceptance_criteria
- 2027-01-02T14:03:32.776893+00:00 (updated-by): Updated: section:steps
- 2027-01-02T14:03:32.885789+00:00 (state-transition): State: pending → completed
