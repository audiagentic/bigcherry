---
id: RUM88
order: 1
plan: patching-radiance-upstream
state: completed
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

1. [x] One function in `comparison_records.py` returns everything a Gate E result line holds: release, quick decode and prefill (both forms the line uses) and each layout's load figures. Tested on the 2130.10.0 and 2140.0.0 rows. No second parser.
2. [x] `feature-report --release-figures --from RESULT`, run in the worktree of the docs pull request: inserts the table row in the Gate E record, writes a small committed data file (release, date, and for each layout its settings digest from `layout_key` and its figures) and writes every page from that file. Done (`--release-figures --from`).
3. [x] Mark the figure blocks on the pages and move the fork pages' figures to the same file; remove the `[builds]` hash list. Done for the fork pages; the hand-written figures of the engine, model and metrics pages in `docs/reference` remain. Done: the model pages and the models index have generated blocks, the engine page holds no figures, and the metrics pages hold older records only.
4. [x] CI. Pull request check, failing: the pages' blocks match the newest PASS row in the same tree. On main, a notice only: `--release-figures --check` says when `engines/radiance` in the release manifest has no Gate E row yet. `bump-run` phase 8 runs the command and stops with `GATE_E` when the row is missing. `--release-figures --check` and its test are in place. No merge gate is added (owner: no gates on generated files).
5. [x] Flash-Next's figures again, with today's settings: bigcherry-4, one short card window once #4091 is merged. That change lets the cache take the memory the experts leave (656,400 tokens instead of 524,300). Speed was not measured with it, so the figures on our pages and on the fork pages belong to the old settings. Use the load runs of the release test on 2140.0.0 at stock power, for this layout only. Record them as a second row of 2140.0.0. The other four layouts are unchanged and keep their figures in it. Until then the pages say that Flash-Next was measured with the earlier cache setting. Done 30 December: the second 2140.0.0 row in the Gate E record; Flash-Next reads the same as before. The fork pages' blocks come from the comparison records and follow with the next comparison run or step 3.
6. [x] One run covers every figure and table (owner, 30 December): the Gate E line also carries the long-prompt prefill, its prompt size and the KV cache tokens of each layout; the front pages' table (peak decode and prefill with client counts, cache size, model and KV quantisation) is written from it. Done: the front-page table is written from the result line.
7. [x] Feature test records come from runs, not from typing: after Gate E and accept runs, `feature-report --run <folder> --record <release>` adds them, using what the logs and `metrics.prom` show acted. Done (`feature-report --run --record`).
8. [x] The power summary (stock against efficient, per model) is written from one data file that the comparison run fills; a model without a comparison says "not compared". The summary is written from `power-summary.json` and says "not compared" where there is no comparison. It is filled by hand: a comparison needs its own card run per model and is not part of Gate E.
9. [x] The feature page: kernel detail on its own generated page with one link; no "set in a shipped layout" column; status is the record links with a short measured figure; every table lists all models, "not used" where so. Done.
10. [x] `bump-run` and the release run the one command; CI checks the pages. Done: `bump-run` runs the command and its check (`bump_steps.pages`).

**Left, 30 December 2026 (parked, owner wind-down):**
- Step 7: feature test records added from run folders (`feature-report --run --record`).
- Step 10: the release flow runs `feature-report --release-figures`; today it is run by hand in a docs PR.
- Engine, model and metrics pages under `docs/reference` still hold hand-written tables (the release block and
  the size table are generated).
- A layout changed without a Gate E shows "not measured" until the next one.

## Detailed Solution & Technical Design

**Pages:** the home page, the engine page, the five model pages, the three metrics pages, the models overview, the fork pages under `docs/public/radiance/`, and the entries of `feature-proofs.json` that rest on a Gate E row. Entries with evidence of their own stay.

**Rows** are PASS, FAIL or SKIP. The newest PASS row gives the figures. SKIP (same runtime and layouts as the last pass, not started) means the pages rightly name the older release and raises no notice.

**Missing figures.** A PASS row without a production layout or one of its figures is refused by name. A layout whose settings digest differs from the data file's shows "Not measured yet with today's settings". An old figure is never shown under a new release's name. CI needs no git history for this.

**A disturbed figure** is not replaced by hand: the repeat is recorded as a second row of the same release, which is then the newest.

**Why the check on main only notifies.** The release pull request raises the version before Gate E can run. A red main after every release would be normal, and would soon be ignored.

`gate-e.sh` stays as it is: it runs from a main checkout, which nobody edits. Text around a block stays hand-written and names no "current" release. Blocks are written with `public_pages.py`; no new CLI entry and no build digest tied to a version.

**Still by hand, and why:**

| Item | Why |
| --- | --- |
| Text around the blocks, diagrams | judgement, not data |
| A gain such as "+11 % at 8 clients" | needs a deliberate comparison of two arms; the run writes the data file, someone decides to run it |
| Stock against efficient power | one more card run per model; not part of Gate E |
| A test record for a feature that leaves no trace in logs or metrics | nothing to read it from |
| Long-context retrieval checks | a separate long run |
| Starting the runs, until `bump-run` does (RUM84) | cards are shared and leased |

## Code Samples & Guidance



## Files

`tools/lab/radiance/comparison_records.py`, `tools/bigcherry/analysis/public_pages.py` and `.toml`, `feature_page.py`, `tools/bigcherry/cli/feature_report.py`, the pages above, their tests.

## Validation

3 January 2027 (AEDT): `feature-report --release-figures --check` passes; the analysis tests, including `test_release_figures.py`, pass.

Card-free:

- The command, run on the recorded 2140.0.0 row, gives the figures that #4084 corrected by hand, and a second run changes nothing.
- With a made-up newer PASS row the check fails and names all pages; after the command it passes. A FAIL row changes nothing.
- A row without one production layout, or without one of the figures, is refused by name.
- One digit changed by hand inside a block fails the check.

## Effort & Risk



## Standards



## Acceptance Criteria

- One command writes every release table and the fork pages' figures from the Gate E result
- A Gate E row cannot merge without its pages; a released version without a row is reported, not failed
- No file maps build hashes to versions
- Flash-Next's figures on all pages were measured with its current settings

## Notes

3 January 2027 (AEDT): closed by bigcherry-2 on the lead's request. Since the last recorded release test (2140.5.0) the Flash-Next and Qwen4 layouts changed, so the pages say "not measured yet with today's settings" until the next Gate E, as designed. Flash-Next's figures matched its settings when step 5 was done (30 December). The criterion that a Gate E row cannot merge without its pages is replaced by the owner's no-gate rule.

30 December 2026: the command and the two front pages are done first (step 1, step 2 for those pages, the newest-row check of step 4); the other pages follow.

30 December 2026: owner bigcherry-2 for steps 1 to 4, bigcherry-4 for step 5. Runs directly after the fork pages (RUM81) and together with steps 2 and 3 of [RUM89](RUM89.md).



## Change Log

- 2026-12-29T17:29:09.445166+00:00 (created-by): Created by bigcherry-2
- 2026-12-29T17:29:19.836467+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2027-01-02T17:33:14.684521+00:00 (state-transition): State: pending → completed
