---
id: RUM88
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T17:29:09.445166+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P1
work: M
---

# One tool writes the release figures into the docs from the Gate E result

## Description

The owner asked (30 December 2026) to automate the release figures in the docs. Pull request #4084 rewrote them by hand from the Gate E result: the home page, the engine page, the model pages and the metrics pages. The pages of the public forks have a generator (RUM81), but it reads comparison records and names releases by build hashes listed in a file.

The question this answers: after a release passes Gate E, can one command bring every page up to date, and does CI notice when nobody ran it?

## Steps

1. [ ] Read the Gate E result line (evidence table of `docs/evidence/2026-11-24-gate-e-runs/README.md`): release, date, layout revision, quick decode and prefill, and each layout's load figures. Reuse the parser of `comparison_records.py`.
2. [ ] Mark the figure blocks on the home, engine, model and metrics pages and write them from that line. Move the fork pages' figures to the same source and remove the `[builds]` hash list.
3. [ ] CI: a page block that differs from the newest result line fails the pull request. A released version (`.release-please-manifest.json`) without a result line or with older pages fails a check on main, after the release.
4. [ ] `gate-e.sh --result` runs the tool after it appends the line, so the line and the pages go into one pull request. The one-command bump (RUM84) calls the same tool.

## Detailed Solution & Technical Design

One module beside `public_pages.py`, with `write` and `--check`, the same block markers (`<!-- generated:NAME -->`). Which layout stands behind which model stays in one table. No build digest is tied to a version: the result line names its release.

The release pull request raises the version before Gate E can run, so a pull request check that demands figures for that version would block the release itself and every change until the gate has run. That is why step 3 splits the check: the check on main is red but blocks nothing (lead agreed, 30 December 2026).

Text around the tables that states something measured (for example a quiet repeat) stays hand-written outside the blocks. A figure the line does not hold is shown as not measured, never carried over.

## Code Samples & Guidance



## Files

A module under `tools/bigcherry/analysis/`, its tests, `tools/lab/radiance/gate-e.sh`, the pages #4084 touched, `docs/public/radiance/`, one CI step.

## Validation

Run the tool on the 2140.0.0 line: the tables equal the ones #4084 wrote by hand, or each difference is explained. Tests: a stale block fails the check; a line with a missing figure writes not measured. No card run.

## Effort & Risk



## Standards



## Acceptance Criteria

- One command writes every release table and the fork pages' figures from the Gate E result line
- CI reports pages that are behind
- Gate E with `--result` leaves line and pages changed together
- No file maps build hashes to versions

## Notes



## Change Log

- 2026-12-29T17:29:09.445166+00:00 (created-by): Created by bigcherry-2
- 2026-12-29T17:29:19.836467+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
