---
id: WSL10
order: 0
plan: run-workspace-lifecycle
state: deprecated
created-at: '2026-12-01T23:07:13.253553+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P2
---

# Tracked evidence storage and provenance preservation audit

## Description

Audit only; no move or deletion without separate explicit owner approval. Per path verify owner, references, active leases/processes, unique data, preservation and restore; uncertainty means HOLD. Snapshot 8ce6583e2: 161MB tracked, 83MB evidence, 51MB recovered work-root results. Duplicate blobs do not imply interchangeable run identity. Three FlashNext parity baselines total 11.4MB; original referenced by script/test.

## Steps

Inventory checksums, references, unique bytes and run identity. Evaluate existing WSL01 object layout and WSL02/03 harvest/retention, no new competing store. Compare retain vs durable storage with verified redundancy and CI/offline access; preserve failures and original path mapping. Protect recovered data and baseline inputs.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

docs/evidence/2026-11-17-work-root-results/; docs/evidence/2026-11-17-kld-runs-men26-rad116-rad18/; docs/reference/engines/radiance/baselines/flashnext-4gpu-parity*.json; tools/lab/radiance/flashnext-parity.sh; tools/tests/lab/test_flashnext_parity.py

## Validation

Hash/ref inventory; verify recovery index; scratch restore/checksum roundtrip; baseline consumer parity. No destructive test.

## Effort & Risk



## Standards



## Acceptance Criteria

Per-bundle disposition and measured benefit with zero unique data or identity loss; no deletion, externalization or deduplication absent separate approval.

## Notes

2026-12-19 plan pass: deprecated, not completed. Evidence is about 100 MiB and the pack is small; no history rewrite is warranted.

## Change Log

- 2026-12-01T23:07:13.253553+00:00 (created-by): Created by agent
- 2026-12-19T03:28:46.686144+00:00 (updated-by): Updated: section:notes
- 2026-12-19T03:29:24.313469+00:00 (state-transition): State: pending → deprecated
