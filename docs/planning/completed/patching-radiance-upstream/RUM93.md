---
id: RUM93
order: 0
plan: patching-radiance-upstream
state: completed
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

1. [x] D-3. All layouts with a base are compared, unpacked tests included (2 January 2027). Four unpacked variants under-declared and now declare what differs; no setting changed. The tail-combine YAML matches its declaration.
2. [x] D-4, D-6, D-7, D-8, D-9 and D-11. The review's own wording is not in the repository, so these were checked by theme: Qwen4 ranks and context and Flash-Next drafting in the layout pages match the production files; dead paths in the current Radiance guides are fixed. Broken examples in llama.cpp sections are left (llama.cpp is deprecated).
3. [x] D-10, D-12, R-CI-13 and T-7. The Gate E record is one table again (26 rows moved back, none edited), the reader takes rows with and without outer bars, and the environment guide has no hand-kept counts and marks its values as examples.
4. [x] Glimmer M2, m1 and m3. `docs/planning/README.md` is generated from the active items; the stray root PID file is removed and `/*.pid` ignored.
5. [x] Glimmer B2 and M3, D-1, D-5 and R-CI-12. Checked 3 January 2027 (AEDT): D-1 fixed (Qwen4 minimum release 2140.7.0); D-5 fixed (the engine page names the current release and the three-card Qwen4 layout); R-CI-12 needs nothing (generated release text is the documented fallback); the generated figures are restored (#4224) and their tests pass. Glimmer B2 and M3 are carried by RUM88 (release reporting) and RUM89 (navigation), by the lead's decision.
6. [x] The 2121.3.0 row is kept and read, and the newest retained result is unchanged. The five Qwen4 helper layouts use a heat file of rank 0 only; their README says so.
7. [x] Recovery of one journal and refusal with several are documented in `layouts/radiance/README.md`, with a card-free test.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`layouts/radiance/`, `tools/tests/release/test_native_profiles.py`, `tools/bigcherry/analysis/`, `tools/docs/`, `docs/{planning,reference,guides,evidence}/`, `config/README.md`, `.gitignore`, `build3.pid`.

`analysis/release_figures.py`, Gate E record, `layouts/radiance/heat/README.md`, `layouts/radiance/README.md`, `serving/power_transaction_acceptance_test.cpp`.

## Validation

Exercise all variants and a deliberate fixture mismatch. Check rendered Gate E rows against the original release order and values. Run the config pages and public pages checks and focused documentation tests. Regenerate the index twice and compare. Confirm the ignored path excludes no evidence.

At d38e6a3ff reconcile 101 PASS records with the 100 previously parsed. Assert identities on a small fixture so future additions are allowed. Check zero, one, busy and multiple journal cases with fake hardware.

3 January 2027 (AEDT): test_native_profiles.py (variants and a deliberate mismatch) and test_release_figures.py pass on the closing branch.

## Effort & Risk



## Standards



## Acceptance Criteria

Every remaining example resolves. All indexed variants declare actual semantic differences. Each feature measurement retains its original release and setting. The index links active work and lifecycle rules. Verify closure of delegated portions against RUM88 and RUM89 without duplicating their generators.

No measured row disappears because of optional table delimiters. Partial heat remains labelled. Recovery guidance matches admission and makes no additional hardware qualification claim.

## Notes

D-1 fixed by #4158. #4160 distinguishes 2140.7.0 from the last recorded 2140.5.0 pass. Gate E follows publication. Glimmer m4 dismissed because native config_init.cpp, main.cpp and tests are present. Glimmer m5 is intentional fork-relative navigation. Do not edit production settings or substitute peaks for feature evidence.

## Change Log

- 2026-12-30T09:09:38.018065+00:00 (created-by): Created by agent

## Reviews

- RV9912
- 2026-12-30T11:47:17.404927+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2026-12-30T11:51:36.640438+00:00 (updated-by): Updated: section:steps
- 2027-01-02T13:31:50.304721+00:00 (updated-by): Updated: section:steps
- 2027-01-02T17:10:43.448172+00:00 (updated-by): Updated: section:validation
- 2027-01-02T17:10:43.577733+00:00 (state-transition): State: pending → completed
