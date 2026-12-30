---
id: RUM93
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-30T09:09:38.018065+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# Check layout declarations, evidence labels and documentation entry points

## Description

Close the documentation gaps outside RUM88 and RUM89. Use 6203e30c6 and edbb96757 for historical evidence. Recheck at implementation because #4158 and #4160 already addressed part of the review.

## Steps

1. [ ] D-3. Compare all indexed test and production variants with their bases, including unpacked tests. Reuse the semantic comparison exclusions. Correct declarations or descriptions, and keep measurement settings unchanged. Verify the tail-combine YAML separately from its page.
2. [ ] D-4, D-6, D-7, D-8, D-9 and D-11. Align the source text and generators with layout-free bundles, native YAML, Qwen4 ranks and context, Flash-Next heat and drafting, and current recipe metadata. Check paths for example commands and tests.
3. [ ] D-10. Restore the Gate E table structure without editing measurements. D-12, R-CI-13 and T-7. Correct the environment, configuration and tooling guides, remove brittle counts, and distinguish examples from host requirements.
4. [ ] Glimmer M2, m1 and m3. Generate a planning landing page from planning metadata, link the existing completion rules and pause notice, and avoid hand-maintained totals. Follow BRC03 for the stray root PID with a narrow ignore. Preserve evidence files and agent attribution. Clarify naming policy if needed.
5. [ ] Glimmer B2 and M3, D-1, D-5 and R-CI-12. Verify the earlier fixes and link RUM88 for release reporting and RUM89 for navigation. Keep feature activation evidence dated. Preserve the generated-notes fallback and distinguish measured results from the latest published release.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`layouts/radiance/`, `tools/tests/release/test_native_profiles.py`, `tools/bigcherry/analysis/`, `tools/docs/`, `docs/{planning,reference,guides,evidence}/`, `config/README.md`, `.gitignore`, `build3.pid`.

## Validation

Exercise all variants and a deliberate fixture mismatch. Check rendered Gate E rows against the original release order and values. Run the config pages and public pages checks and focused documentation tests. Regenerate the index twice and compare. Confirm the ignored path excludes no evidence.

## Effort & Risk



## Standards



## Acceptance Criteria

Every remaining example resolves. All indexed variants declare actual semantic differences. Each feature measurement retains its original release and setting. The index links active work and lifecycle rules. Verify closure of delegated portions against RUM88 and RUM89 without duplicating their generators.

## Notes

D-1 fixed by #4158. #4160 distinguishes 2140.7.0 from the last recorded 2140.5.0 pass. Gate E follows publication. Glimmer m4 dismissed because native config_init.cpp, main.cpp and tests are present. Glimmer m5 is intentional fork-relative navigation. Do not edit production settings or substitute peaks for feature evidence.

## Change Log

- 2026-12-30T09:09:38.018065+00:00 (created-by): Created by agent
