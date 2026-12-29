---
id: RUM80
order: 1
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T01:54:03.292420+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: M
priority: P1
---

# Comparison gate: old build against new before a release

## Description

Gate E proves that a published release installs, starts, answers and stops. It records speeds but does not judge them, and it runs after publishing. A slower or less accurate build can therefore ship.

The owner approved a separate comparison gate on 29 December 2026. It runs before the release, on the new build, and compares it with results that are already recorded for the same model, layout, cards and power profile. The old build is started only when a result falls outside the recorded spread, or when there is no comparable record. One script gives one PASS or FAIL, and its results become the next baseline.

A bump must be fast, since the next upstream release can arrive before the last one is done. So no test runs that a record already answers or that the change cannot affect. Its first use is the bump to Radiance 2.14.0 ([RUM79](RUM79.md)), as step 8 of that plan. After that it runs for every release that changes kernels or the engine.

Why ms per step: in Gate E the quick decode sample of the 27B fell from 207 to 192 tokens/s while its ms per step held. Tokens/s also follows how many drafted tokens are accepted, so it cannot tell a slower engine from a different text.

## Steps

1. [x] **The script and its settings file** (bigcherry-5, card-free, while RUM79 part A is in review). `bump_sweep.py` becomes `comparison_gate.py`; the old name goes away.
2. [x] **Choice of layouts** from the two builds, with the reason printed for each one that runs or is left out.
3. [x] **The results file**: import the recorded Gate E loads of all five production layouts, 2130.6.0 to 2130.9.0 and older ones where the layout is the same, and the stored quality scores.
4. [x] **Gate E flag** for a big drop against the previous release (its own small part of the same PR).
5. [x] **Card-free tests**, then review by bigcherry-3 and merge.
6. [x] **First real use**: the 2.14.0 build, in RUM79's card window. 2130.9.0 is started once for the checks that have no record yet.
7. [x] Moved to [RUM84](../../active/patching-radiance-upstream/RUM84.md), where the script applies the self-recorded reference rule.
8. [x] Moved to [RUM84](../../active/patching-radiance-upstream/RUM84.md).

## Detailed Solution & Technical Design

### Where it sits

| | Comparison gate | Gate E |
|---|---|---|
| When | before the release | after publishing |
| Runs on | the new build, against recorded results | the published archive, installed fresh |
| Question | is it as good and as fast as the last one? | does it install, start, answer and stop? |
| Result | PASS or FAIL, blocks the release | PASS or FAIL, plus a flag for a big drop |

Power profile (stock, as in Gate E), layout files and heat files are those of the stored result. A settings key that only one build knows is an error that names the key, not a silent difference.

### Which layouts run

Only the production layouts that the change can affect:

- **Kernels:** a layout runs if a kernel it selects differs between the builds. Use the existing kernel listing and device-code comparison (`kernel-reach`, `kernel_code_compare.py`).
- **Engine or host code:** if the engine program, an exchange library or `bc-serve` differs, all five layouts get the speed checks. The cache and the model switch run only if cache, serving or memory code differs.
- **Quality** runs only where a selected kernel or a weight or cache format changed its arithmetic. Equal device code needs no quality run.
- `--layouts` and `--all` override the choice. The report says that they were used. An unknown reach counts as affected.

For 2.14.0 nearly everything differs, so expect all five.

### Layers

The owner asked on 29 December 2026 for a bump to be tested in layers. Each layer starts only when the one before it has passed, so a broken build is found in minutes and not after an hour of timing.

| Layer | What runs | Finds |
|---|---|---|
| 0. Card-free | full test suite, kernel choice and device code against the old build, new early refusals in upstream launchers that our rows call | wrong ports, lost rows, refused arguments |
| 1. Quick pass | all five production layouts, one start each: start report read, one short answer, one 32,768-token prompt with a hidden fact that the answer must give, eight clients at once, a second turn that reuses the first. ms per step is looked at, not judged | stops, faults, wrong answers, large slowdowns |
| 2. Quality | layouts whose arithmetic changed | wrong numbers |
| 3. Timings | full speed and long prompt, once, only where kernels, scheduling or exchange code changed | small losses |

Layers 0 to 2 may share the host with other work. Layer 3 needs it quiet. A fix found in layer 1 or 2 gives a new build, so timings wait until both have passed on all layouts.

In the 2.14.0 bump the four card failures were a fault on the R9700, a stop of Glimmer on a long prompt, a stop of NemoChonk on a large prompt step and 6 ms a step lost on the 27B. Layer 1 aims at all four. They were found one after another, between long runs.

**Results that stay valid for a later build of the same bump.** Compare the later build with the one that was measured:

| What differs | Runs again |
|---|---|
| Tests, documents or gate settings that leave the build equal | nothing |
| Host code of one kernel library, device code equal | layer 1 on all layouts; layers 2 and 3 where a layout selects a row of the changed launcher |
| Device code of some kernels | layer 1; layers 2 and 3 on the layouts that select them |
| Engine scheduling, queues, launch order or exchange | layer 1; layer 3 on all layouts; the model switch; quality only if arithmetic changed |
| Cache, session or memory code | layer 1; the model switch |
| Weight or cache format, or unknown reach | everything it can reach |

Results stay under the build that produced them. The evidence names that build and the comparison that carries them over.

### The checks

| Check | Measured | Recorded results today |
|---|---|---|
| Speed, 1 and 8 clients | ms per step; tokens/s and accepted tokens per step beside it | Gate E's fixed load, all five layouts, several releases |
| Long prompt | time to first token of a long prompt beside running replies, and alone from cold | beside running replies: Gate E. Cold: Flash-Next only (MRC10) |
| Long context | a hidden fact found again deep in the context, no stall or fault; part of the quick pass, not timed | not needed |
| 27B with drafting on | accepted tokens per step and tokens/s | Gate E's load, which runs with drafting on |
| Quality | mean KL, p99 and first-choice agreement against the saved reference, drafting off | references and scores for the 27B and Flash-Next |
| Model switch away and back | the last conversations come from the RAM cache, right answers, no blocking waits; stop and reload time | Flash-Next (RSC44 step 8) |

The speed check is Gate E's own load, `gate_e_load.py`, unchanged. That is what makes the old records usable, and each later Gate E adds one more for nothing.

One start of a layout serves its speed and long prompt checks. Quality and the switch have their own. The switch runs once, over two layouts, since the code is the same for all.

Quality needs a run only when arithmetic changed. The Flash-Next reference comes from the two-card layout, so that layout is scored. NemoChonk needs a second run with another step size beside it, since that alone moves its score by 0.004 to 0.005. A layout with changed arithmetic and no reference is reported as `NOT CHECKED: no reference`. The gate fails until one is recorded or the lead accepts it by name.

### Comparable records

A stored result is used when model files, layout, cards, power profile, cache format, load file and measurement settings are equal. The key is made from their digests. The build is not part of the key; it is what is being compared. A changed driver or ROCm version starts a new series, unless that change is what the run tests.

Comparing with other days costs some sharpness: the recorded spread includes differences between days. The confirmation below runs in one session and removes them.

### Verdict

1. Start the new build once. A reading no worse than the worst of the last five comparable records passes. The old build is measured as well only where there are fewer than three records and none of its own; with fewer than three, a reading counts as outside only beyond 1 %.
2. A reading outside is repeated against the old build in the same session: old, new, then new, old. Only that layout and that check.
3. A loss stands only if every new reading, the first included, is worse than every old reading of the session. If it does, a third pair (old, new) runs under the same rule, and only then does the gate fail, whatever the size of the loss. Otherwise it passes and the figures are printed.
4. Quality has no pairs, since the score repeats: the old build is scored once if it has no record, and the new score fails above the limits in the settings file (mean +10 %, p99 +20 %, first choice -0.3 points).
   A layout whose reference was recorded by the old build itself scores zero there, so any other rounding fails. It is judged on its other_step scores alone (NemoChonk).
5. The model switch is judged on correctness only: a lost conversation, a wrong answer or a blocked or failed restore fails. Stop and reload times are recorded and never start the old build.
6. Wrong answers, faults, stalls and lost conversations fail at once.

**Slow drift.** Many small losses can each stay inside the spread. So the script also compares the middle of the last three records with the middle of the first three in the series. If they are further apart than the spread within each group, it reports the drift, and that layout goes to rules 2 and 3 against the oldest release that still starts. This needs no extra run when there is no drift.

The lead or the owner can accept a named loss with `--accept LAYOUT/CHECK=PLAN-ID`. The result then reads `PASS with accepted losses` and lists them.

### Stored results

One tracked file holds one row per build, layout and check: the key, the build identity, the figures and the date. A passing gate or Gate E adds its rows; a failed build's rows are marked and never serve as a baseline. The file holds figures only, no logs, prompts or machine names.

### Result and time

The run takes one `gpu` lease and writes one table, one JSON file and one last line: `PASS`, `PASS with accepted losses` or `FAIL: <checks>`. The exit code follows. Finished layouts are kept, so an interrupted run goes on where it stopped, as long as the build and the settings are unchanged. `--dry-run` prints the layouts, the checks, the records found, the reasons and the expected time without a card.

`--checks` runs only the named checks, so that those which need no quiet host can run first. Such a run ends `INCOMPLETE` and stores nothing; a later run with the same output folder does the rest.

The run says at the start what it compares: the build, the records it compares with, power profile, layouts and the runtime settings the engine reports.

### Card time of a bump

Estimates; the first run replaces them with measured times.

| Step | First time (2.14.0) | Later bumps |
|---|---:|---:|
| Replay of changed kernels | 15 min | 15 min |
| New build, five layouts: quick pass, speed, long prompt | 40 min | 40 min |
| Old build for the checks without a record | 25 min | 0 |
| Quality, where arithmetic changed | 30 min | 0 to 30 min |
| Model switch | 10 min | 10 min |
| Checks for this version only (staging on and off, a Glimmer image) | 10 min | 0 to 10 min |
| Gate E after publishing | 15 min | 15 min |
| **Total** | **about 2 h 25 min** | **about 1 h 20 min to 2 h** |

Each result outside its spread adds about 15 minutes for that layout. Alternating both builds over all five layouts, as first planned, would have taken about twice as long.

### Repeated work removed from the bump

- **Flash-Next parity with three launches per build** and the **27B speed table** in section 4 of the skill: the gate replaces both.
- **Kernel rows.** `accept --only libr3d-bc-own-rows` and the kernel replay test the same rows. Run one replay, and only for rows whose device code changed.
- **The graph listing** of the card-free step also chooses the layouts for the gate. It is made once.
- **One build.** The build of `pin-bump` is the one that the replay and the gate use.
- **Gate E** starts `glimmer15-tp3-iq8r` too, which is not a production layout. It is dropped. If the published runtime files equal the ones already tested, Gate E already skips the starts.
- **ROCm comparison (part C).** The gate's stored results on ROCm 7.2.4 are its old side, so only the 10.1 build runs. The release does not wait for it.

### Gate E

Gate E keeps its job. It gains one flag: when ms per step at 1 client, for easy or real prompts, or the 8-client rate is more than 10 % worse than the last recorded release with the same layout, the line gains `CHECK SPEED: <layout> <figure> <old> -> <new>`. The flag does not change its PASS or FAIL. The quick 128-token decode sample is still recorded and is not used for the flag.

## Code Samples & Guidance

```bash
python3 tools/lab/radiance/comparison_gate.py --new <build root> --old <release root> --out <evidence folder> --dry-run
python3 tools/lab/radiance/comparison_gate.py --new <build root> --old <release root> --out <evidence folder>
```

`--old` is only started when it is needed.

```toml
# comparison_gate.toml
[layout.qwen27b-tp3-long-q8]
checks = ["speed", "long-prompt", "quality", "switch"]
reference = "qwen27b-bf16-corpus4"
```

## Files

`tools/lab/radiance/bump_sweep.py` (becomes `comparison_gate.py`), new `comparison_gate.toml` and the results file beside it, `tools/lab/radiance/gate-e.sh`, `tools/lab/radiance/README.md`, `tools/tests/lab/`, `docs/reference/benchmarks/WORKLOADS.md`, `docs/reference/build/RELEASES.md`, `.claude/skills/bump-radiance/SKILL.md`.

Reuse, do not copy: `bigcherry.bench.served_run` and `workloads` (starts and loads), `gate_e_load.py` (its fixed prompts), `needle_probe.py`, `bc-serve quality` with the thresholds of `27b-native-kld.json`, `flashnext_parity.py`, `kernel_code_compare.py`, `bigcherry results` for the stored records, and the steps of the RSC44 switch check.

## Validation

**Card-free.** Tests with made-up records: a reading inside the recorded spread passes and never starts the old build; one outside starts it for that layout and check only; a loss in all three pairs fails; level builds with an outlier pass; fewer than three records and none of the old build start it and store both results; another layout, power profile, cache format or load file is not comparable; a failed build's rows are never a baseline; slow drift is found; an accepted loss is named; a missing reference fails; changed kernels select the right layouts; an unknown reach selects the layout; an interrupted run goes on. Gate E's flag appears at a drop of more than 10 % and leaves the verdict alone.

The recorded 2130.9.0 loads, judged against the releases before it, are a free test of the rule: see how many readings would have asked for the old build, before any card is used.

**Cards.** The 2.14.0 run. No separate trial run.

## Effort & Risk

M. About 400 lines, most of it moved from existing tools.

- **Stored results hide a small loss.** A loss inside the spread is not seen at once. The drift check finds it when it adds up, and the kernel replay shows a slower kernel directly.
- **False alarms** cost about 15 minutes each, not a failed gate.
- **A lane build is not an installed release.** MRC10 found a local build within 0.053 % of the released one.

## Standards

docs/standards/ARCHITECTURE_STANDARDS.md. Settings live in the file, not in the script. No model name in the script's logic.

## Acceptance Criteria

- One command compares two builds and ends in PASS or FAIL with a matching exit code
- Only affected layouts and checks run and each choice has a printed reason
- The old build is started only for a result outside the recorded spread or without a comparable record
- Each passing run is stored and serves as the next baseline
- Moved to [RUM84](../../active/patching-radiance-upstream/RUM84.md) (step 3); done by hand for 2.14.0: a build passes the quick pass on all five production layouts before any quality run or timing
- Moved to RUM84 (step 4); done by hand for 2.14.0: for a later build of the same bump, the script names what must run again and why
- Quality, ms per step, long prompt, long context, drafting on the 27B, model switch and slow drift are covered
- A confirmed loss fails the gate whatever its size, unless the lead or owner accepted it by name
- Gate E only gains the flag
- The 2.14.0 bump was judged with it before its release

## Notes

29 December 2026: the owner approved the gate and its scope, relayed by bigcherry-1. It is not a second Gate E, and Gate E takes over none of its checks.

Same day: the owner asked for fast bumps. Stored results replace the alternating runs, and the old build is started only when needed.

Same day: the owner asked for layered testing, relayed by bigcherry-1. Layers and the rules for results that stay valid were added. The owner also agreed to drop the separate long-context timing. Its answer check stays in the quick pass: the quality texts are short and the other loads do not check what is said, so nothing else finds a wrong answer from deep in the context.

30 December 2026: closed. The gate judged 2.14.0 before its release: it found the 27B decode loss, which was fixed, and two small losses that were accepted by name (RUM82). Its one wrong FAIL, a reference recorded by the old build, and the two criteria marked above are in RUM84.

## Change Log

- 2026-12-29T01:54:03.292420+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T10:44:02.250376+00:00 (updated-by): Updated: order=1
- 2026-12-29T11:09:18.727207+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-29T11:10:45.003379+00:00 (updated-by): Updated: section:steps
- 2026-12-29T11:11:41.578530+00:00 (updated-by): Updated: section:steps
- 2026-12-29T15:37:57.848171+00:00 (state-transition): State: pending → completed
