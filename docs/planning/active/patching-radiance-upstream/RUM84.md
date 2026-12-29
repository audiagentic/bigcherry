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
work: M
---

# Comparison gate: fair quality references, a quick pass and results that carry over

## Description

The first use of the comparison gate, on Radiance 2.14.0, found four real faults and one wrong FAIL. It also needed three things done by hand. The owner asked on 29 December 2026 for a plan to fix the measurements. The work starts after the 2.14.0 release and needs almost no card time.

1. **An unfair quality reference.** NemoChonk, Glimmer and Qwen4 have no independent reference, so 2130.9.0 recorded one. It then scores zero against itself, and any build that rounds differently fails. NemoChonk failed this way, while both builds were equally far from the reference at another step size.
2. **No quick pass in the script.** The layers of [RUM80](RUM80.md) ask for one before quality and timings. It was run with a script outside the repository.
3. **No comparison of two builds of the same bump.** Which results stay valid for a later build was worked out by hand, file by file.

## Steps

1. [ ] **References know who recorded them.** The settings file names the build that recorded a reference. If that is the old build, only the scores at the other step size are judged, new against old, with the usual limits. The same-step score is printed as information. Glimmer and Qwen4 get another step size too.
2. [ ] **Level texts.** Print perplexity of both builds beside the scores, and how many sure positions changed. Printed only, until a limit has been tried on stored scores.
3. [ ] **`quick` check** for all production layouts: start report read, one short answer, one 32,768-token prompt with a hidden fact, eight clients at once, a second turn. It fails on a stop, a fault or a wrong answer. ms per step is printed. It runs first; quality and timings do not start for any layout before all have passed. The `long-context` check goes away.
4. [ ] **`--carry-from <build>`**: compares the new build with an earlier one that has results, prints what differs and what must run again, by the table in RUM80, and carries the rest over. A carried result names the build that was measured.
5. [ ] **Text.** Section 4 of the bump-radiance skill and the release page name this one command. Checks the script covers are removed from the text (from RUM80).

Implementer: codex-rum64-212. Review: bigcherry-3. One pull request.

## Detailed Solution & Technical Design

**Who recorded a reference.** `recorded_by` beside `reference` in `comparison_gate.toml`. When it is missing, the reference counts as independent, as for the 27B (BF16) and Flash-Next. A new self-recorded reference is not needed at each release: it stays, and later builds are compared at the other step size as well.

**Answers in the quick pass.** Ask in plain words and accept the word anywhere in a short reply. Two false alarms came from wording: a prompt that said to ignore earlier tasks was refused by Flash-Next, and "spell that word" was read literally by Qwen4.

**Comparing builds.** For every library and the engine program: equal bytes, or equal device code with different host code, or different device code. Debug sections and build ids do not count. For changed device code, the graph listing says which layouts select it. For changed host code of one kernel library, the changed launchers are named by hand in the call and the reason is stored; without a name every layout that loads the library counts as affected. A changed engine program always asks for the quick pass and all timings, since scheduling cannot be judged from the file.

**A build is one identity.** Results stay under the build that produced them; nothing is copied to the new build's rows.

## Code Samples & Guidance

```toml
[layout.nemochonk-tp3-xtx]
reference = "nemochonk-iq8r-corpus4-2130.9.0"
recorded_by = "2130.9.0"
other_step = 1024
```

## Files

`tools/lab/radiance/comparison_gate.py`, `comparison_runs.py`, `comparison_records.py`, `comparison_gate.toml`, `tools/tests/lab/test_comparison_gate.py`, `.claude/skills/bump-radiance/SKILL.md`, `docs/reference/build/RELEASES.md`. Reuse `kernel_code_compare.py` and `needle_probe.py`.

## Validation

**Card-free**, on the stored 2.14.0 results:

- NemoChonk's scores pass with the new rule; the same scores with a mean 15 % higher at the other step size fail.
- An independent reference is judged as before.
- Builds 35857e69 and 99e803e3: only NemoChonk and the quick pass are asked for. Builds with a changed engine program: all timings.
- A quick pass with a wrong hidden fact stops the run before quality and timings.

**Cards.** One quick pass on the installed 2.14.0, about 15 minutes. It can share its starts with other work, for example Gate E.

## Effort & Risk

M. The risk is a rule that lets a real loss through: at another step size the scores scatter more, so a small loss of accuracy is harder to see. An independent reference is better where one can be made; that needs the original weights and card time, and is left out here.

## Standards

docs/standards/ARCHITECTURE_STANDARDS.md. No model name in the script's logic.

## Acceptance Criteria

- A build that only rounds differently from the build that recorded the reference does not fail
- A stop, a fault or a wrong answer on any production layout is found before a quality run or a timing starts
- For a later build of a bump the script names what runs again and why, and carries over the rest with the measured build named
- The skill and the release page name one command

## Notes

29 December 2026: asked for by the owner, relayed by bigcherry-1.

## Change Log

- 2026-12-29T11:11:26.415592+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T11:11:30.375061+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
