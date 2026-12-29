---
id: RUM84
order: 4
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T11:11:26.415592+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P1
work: L
---

# Comparison gate fixes and one command for a pin bump

## Description

The first use of the comparison gate, on Radiance 2.14.0, found four real faults and one wrong FAIL. It also needed three things done by hand. The owner asked on 29 December 2026 for a plan to fix the measurements. The work starts after the 2.14.0 release and needs almost no card time.

1. **An unfair quality reference.** NemoChonk, Glimmer and Qwen4 have no independent reference, so 2130.9.0 recorded one. It then scores zero against itself, and any build that rounds differently fails. NemoChonk failed this way, while both builds were equally far from the reference at another step size.
2. **No quick pass in the script.** The layers of [RUM80](../../completed/patching-radiance-upstream/RUM80.md) ask for one before quality and timings. It was run with a script outside the repository.
3. **No comparison of two builds of the same bump.** Which results stay valid for a later build was worked out by hand, file by file.

**One command for the rest of a bump.** Once the port is done and reviewed, everything up to the release is a fixed list. For 2.14.0 it was passed by hand between four sessions: build, card tests, promotion, rebuild, evidence, release record, full suite, push, merge. Much of the last evening went into the hand-overs, not into tests. One command, `bump-run`, runs the list, stops only at a named failure and goes on where it stopped. It comes after steps 1 to 5, because it relies on the quick pass, the fair references and `--carry-from`.

## Steps

1. [ ] **References know who recorded them.** The settings file names the build that recorded a reference. If that is the old build, only the scores at the other step size are judged, new against old, with the usual limits. The same-step score is printed as information. Glimmer and Qwen4 get another step size too.
2. [ ] **Level texts.** Print perplexity of both builds beside the scores, and how many sure positions changed. Printed only, until a limit has been tried on stored scores.
3. [ ] **`quick` check** for all production layouts: start report read, one short answer, one 32,768-token prompt with a hidden fact, eight clients at once, a second turn. It fails on a stop, a fault or a wrong answer. ms per step is printed. It runs first; quality and timings do not start for any layout before all have passed. The `long-context` check goes away.
4. [ ] **`--carry-from <build>`**: compares the new build with an earlier one that has results, prints what differs and what must run again, by the table in RUM80, and carries the rest over. A carried result names the build that was measured.
5. [ ] **Text.** Section 4 of the bump-radiance skill and the release page name this one command. Checks the script covers are removed from the text (from RUM80).

Implementer: codex-rum64-212. Review: bigcherry-3. One pull request for steps 1 to 5.

6. [ ] **`bump-run`**: phases 1 to 8 of the design below, resumable. `--dry-run` prints the phases, the lease of each and what is already done.
7. [ ] **Evidence written by the command** from the gate's results: tables, accepted losses, graph lists, model page figures, plan ticks, change event. Text by a person is optional, never a condition.
8. [ ] **Merge and release** through the existing `pin-release`, started from the bump branch, so that one merge brings the port and its release record. Gate E follows on its own.
9. [ ] **First use** on the next bump, after a dry run on the finished 2.14.0 bump. Sections 3 to 5 of the bump-radiance skill then name this command.

Steps 6 to 9 are a second pull request, by the same implementer and reviewer.

10. [ ] **Release figures on our own pages come from the Gate E row.** One command writes them on the home page, the engine page, the model pages and the feature page; a check in CI fails while any of them names an older release than the newest PASS row. A small pull request of its own. It needs none of the other steps and can go first; `bump-run` then calls it in phase 8.

## Detailed Solution & Technical Design

**Who recorded a reference.** `recorded_by` beside `reference` in `comparison_gate.toml`. When it is missing, the reference counts as independent, as for the 27B (BF16) and Flash-Next. A new self-recorded reference is not needed at each release: it stays, and later builds are compared at the other step size as well.

**Answers in the quick pass.** Ask in plain words and accept the word anywhere in a short reply. Two false alarms came from wording: a prompt that said to ignore earlier tasks was refused by Flash-Next, and "spell that word" was read literally by Qwen4.

**Comparing builds.** For every library and the engine program: equal bytes, or equal device code with different host code, or different device code. Debug sections and build ids do not count. For changed device code, the graph listing says which layouts select it. For changed host code of one kernel library, the changed launchers are named by hand in the call and the reason is stored; without a name every layout that loads the library counts as affected. A changed engine program always asks for the quick pass and all timings, since scheduling cannot be judged from the file.

**A build is one identity.** Results stay under the build that produced them; nothing is copied to the new build's rows.

**The command.**

```sh
python3 -m bigcherry --engine radiance bump-run v2.15.0 --old <installed release> --summary @summary.md
```

| | Phase | Uses | Lease | Stops with |
|---|---|---|---|---|
| 1 | **Ready.** Clean branch, main merged in, engine files unchanged since the reviewed commit | git, `pin-status` | none | `NOT_REVIEWED`, `BEHIND_MAIN` |
| 2 | **Port gates and build.** Ends with the build that all tests use | `pin-bump --resume` | build | pin-bump's own codes |
| 3 | **Card-free suite**, and the CI commands that differ from it (`unittest discover`, the host scheduler gate) | the commands of the CI workflow files | build | `SUITE_FAILED: <tests>` |
| 4 | **Quick pass and kernel rows** on all production layouts | gate `quick`, one kernel replay | gpu | `STOP`, `FAULT`, `WRONG_ANSWER`, `ROW_DIFFERS` + layout |
| 5 | **Quality, then timings and the model switch**, only what the change reaches | comparison gate | gpu, quiet host for timings | `QUALITY`, `LOSS`, `SWITCH` + layout and figure |
| 6 | **Record.** Promote the candidate patches, write evidence, docs and release record, commit | gate results, `pin-bump` | build | `CODE_CHANGED`, `DOCS_FAILED` |
| 7 | **Suite again, push, merge, release** | phase 3, `pin-release` | build | `CI_FAILED: <check>`, `HELD` |
| 8 | **Gate E** on the published archive; its row and the release figures on every page go into one small docs pull request | `gate-e.sh <tag> --wait`, the page command of step 10 | gpu | `GATE_E` + layout, `PAGES_STALE: <page>` |

**It calls existing commands and holds no rules of its own.** What passes is decided by the gate, `pin-bump`, CI and `pin-release`. The command only orders them, keeps their results and says where it stopped.

**One composition from the start.** In 2.14.0 two fixes were tested as an experiment and promoted afterwards. That changed the build's identity, forced a rebuild and a check by hand that the code was the same. So the command builds with the candidate patches named in the bump's experiment entry, promotes them itself in phase 6, rebuilds, and compares the two builds by their code: every section except build ids, compiler-generated names (`__hip_cuid_*`, `__hip_gpubin_handle_*`) and the tables that hold them. Equal code keeps all card results. Any other difference is `CODE_CHANGED` and goes back to phase 4 by the table in [RUM80](../../completed/patching-radiance-upstream/RUM80.md). `--carry-from` uses the same comparison.

**Resume.** Each phase stores its result with a digest of its inputs: the engine files (the digest `pin-bump` already makes), the tests, the layouts, the reference and the old release. The same command later skips every phase whose inputs are unchanged. A change to documents repeats only the document tests and the suite. A tested build is kept until the release is out; a rebuild never overwrites it.

**Leases** are taken for one phase at a time, with `--wait`, never over the whole run. Timings ask for the quiet host as today.

**Release figures (step 10).** After 2.14.0 the home and model pages still showed 2130.10.0, and the owner found it. The release is named by hand on 11 pages, and ten of them repeat the same tables: the home page, the engine page, five model pages and three metrics pages; the models overview only names the release. Nothing compares them with the Gate E record.

- **Source:** the newest PASS row in the [Gate E record](../../../evidence/2026-11-24-gate-e-runs/README.md), which already holds every figure shown: quick decode and prefill, the load rates, the mixed first token, release and layout revision. The upstream version and commit come from the release record of the pin.
- **Blocks:** the release line and both tables sit between `<!-- generated:release -->` and `<!-- /generated -->`, as on the public fork pages. A page names its layouts in its block; the home and engine page show all production layouts. Reuse `public_pages.py` for finding and writing blocks. Text around a block stays hand-written and names no "current" release.
- **Feature page:** the entries of `feature-proofs.json` that rest on a Gate E row take release and figure from the same row. Entries with evidence of their own stay as they are.
- **Command:** `feature-report --release-figures` writes, with `--check` it only compares. The check runs with the docs tests. Since the new row and the pages are compared in the same tree, a pull request that records a Gate E row cannot merge without its pages.
- **A row that lacks a figure** or a production layout is an error that names it. The old figure is never kept under the new release's name.
- **A figure that was disturbed** (the 27B's quick sample on 2130.10.0) is not replaced by hand. The repeat is recorded as a second row of the same release, which is then the newest.

The public fork pages keep their own source, the comparison gate's results (RUM81), since they are written before the release exists.

**After a stop** the command prints one line (code, layout, figure), the log, what stays valid and the next step, and sends the same line to the lead. It never tries a failed test again on its own. The only repeats are the paired readings the gate already prescribes and one new try of a failed download. After a GPU fault nothing else starts: the cards need a health check first.

**Merge without a check by a person** (owner's decision, see Notes). A full pass merges at once; the command asks nobody. A full pass means that every phase before the merge passed on the reviewed engine files and CI is green. An accepted loss counts only with the name of who accepted it. On a pass `pin-release` runs on the bump branch: it records the evidence, removes the transition marker, opens or reuses the pull request, waits for the required checks and merges. The release then publishes itself, as today. `--through record` stops before the push. The label `release:hold` on the release pull request holds the release after the merge, as today.

**What still needs someone:**

| What | Who | When |
|---|---|---|
| Port the patches, decide what an upstream change means for ours | implementer | before |
| Review the port. The command takes the reviewed commit and refuses if engine files changed since | a second agent | before |
| The public release summary, `summary.md` | implementer, read by the reviewer | before |
| A named failure: find the cause, fix, review the fix | implementer | on a stop |
| Accept a loss: `--accept LAYOUT/CHECK=PLAN-ID` with the name of who decided. A loss in decode speed needs the owner | owner or lead | on a stop |
| A quality reference for a new model or cache format | implementer | on a stop |
| Health check after a GPU fault | the lead | on a stop |
| Layout changes, downloads, credentials, anything sent upstream | owner | never part of the command |
| Switch the production server to the new release | owner or lead | after Gate E |

Everything else runs without anyone.

## Code Samples & Guidance

```toml
[layout.nemochonk-tp3-xtx]
reference = "nemochonk-iq8r-corpus4-2130.9.0"
recorded_by = "2130.9.0"
other_step = 1024
```

## Files

`tools/lab/radiance/comparison_gate.py`, `comparison_runs.py`, `comparison_records.py`, `comparison_gate.toml`, `tools/tests/lab/test_comparison_gate.py`, `.claude/skills/bump-radiance/SKILL.md`, `docs/reference/build/RELEASES.md`. Reuse `kernel_code_compare.py` and `needle_probe.py`.

For step 10: `tools/bigcherry/analysis/public_pages.py`, `feature_page.py`, `tools/bigcherry/cli/feature_report.py`, the 11 pages and their tests.

For steps 6 to 9: a new `tools/bigcherry/release/bump_run.py` with its entry in `tools/bigcherry/cli/`, `tools/tests/release/test_bump_run.py`; it calls `pin_bump.py`, `pin_release.py`, `pin_status.py`, `comparison_gate.py` and `gate-e.sh`.

## Validation

**Card-free**, on the stored 2.14.0 results:

- NemoChonk's scores pass with the new rule; the same scores with a mean 15 % higher at the other step size fail.
- An independent reference is judged as before.
- Builds 35857e69 and 99e803e3: only NemoChonk and the quick pass are asked for. Builds with a changed engine program: all timings.
- A quick pass with a wrong hidden fact stops the run before quality and timings.

**Cards.** One quick pass on the installed 2.14.0, about 15 minutes. It can share its starts with other work, for example Gate E.

**`bump-run`, card-free**, with stand-ins for the called commands:

- Each stop code: the command ends there, later phases do not start, a second call goes on at that phase.
- A changed engine file repeats phases 2 to 5; a changed document repeats neither build nor card tests.
- An engine file changed after the review is refused, and so is a build that differs in code from the tested one. The tested 2.14.0 build 99e803e3 and its rebuild count as equal.
- A loss without `--accept` never reaches the push; the name of who accepted it is in the record.
- `--through record` stops before the push; with `release:hold` the command ends at `HELD` after the merge.

Then a dry run on the 2.14.0 bump, then the next real bump.

**Release figures, card-free:**

- The command, run on the recorded 2140.0.0 row, gives the figures that were corrected by hand in #4084, and a second run changes nothing.
- With a made-up newer PASS row the check fails and names all pages; after the command it passes. A FAIL row changes nothing.
- A row without one production layout, or without one of the figures, is refused by name.
- One digit changed by hand inside a block fails the check.

## Effort & Risk

M. The risk is a rule that lets a real loss through: at another step size the scores scatter more, so a small loss of accuracy is harder to see. An independent reference is better where one can be made; that needs the original weights and card time, and is left out here.

L with the second part; two pull requests. The command must not become a second release system: a rule that is missing goes into the called tool. Its main risk is a merge that nobody looked at, which the owner has accepted. It is limited by the review tied to the commit, the unchanged CI checks, the owner's word for each decode loss, and the two ways to hold a run.

## Standards

docs/standards/ARCHITECTURE_STANDARDS.md. No model name in the script's logic.

## Acceptance Criteria

- A build that only rounds differently from the build that recorded the reference does not fail
- A stop, a fault or a wrong answer on any production layout is found before a quality run or a timing starts
- For a later build of a bump the script names what runs again and why, and carries over the rest with the measured build named
- The skill and the release page name one command

- A reviewed branch that passes reaches the published release and Gate E with one command and no hand-over
- Every stop names the check, the layout and the figure, and the same command goes on from there
- No loss and no changed engine code reaches main without the name of who accepted or reviewed it
- After a release no page of ours shows an older release's figures as the current ones: the Gate E row cannot merge without them
- The start, the stops and the end of each run are recorded, so that the hands-on time of a bump can be compared with the next

## Notes

29 December 2026: asked for by the owner, relayed by bigcherry-1.

Same day: the owner approved the second part (one command) and decided that a full pass merges with no human check ("Merge without check"). Both relayed by bigcherry-1.

30 December 2026: step 10 added. The owner found the home and model pages still on 2130.10.0 after the 2.14.0 bump (relayed by bigcherry-1; corrected by hand in #4084).

## Change Log

- 2026-12-29T11:11:26.415592+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T11:11:30.375061+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-29T14:04:41.377627+00:00 (updated-by): Updated: section:title, work='L', section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-29T17:14:13.075904+00:00 (updated-by): Updated: section:notes
