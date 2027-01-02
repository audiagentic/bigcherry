---
id: RUM89
order: 2
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T17:37:50.219786+00:00'
breadth: ''
skill: ''
created-by: bigcherry-3
priority: P1
work: M
---

# Radiance pages of this repository: shorter, current and without contradictions

## Description

Owner, 30 December 2026: "I want a review of the docs." This item holds the review of the repository's own pages: home, get started, engine, models, metrics and configs. All links were checked and none is broken. The pages of the public forks are handled in #4073 ([RUM81](../../completed/patching-radiance-upstream/RUM81.md)).

**In short.** The figures are right for 2140.0.0, but the same text stands on up to ten pages, some statements are out of date or contradict each other, and a new reader has to pass internal remarks before finding out how to start a model.

## Steps

1. [x] Remove or correct what is wrong (table A). Left for step 2: the status and release on the features page, which a generator writes.
2. [x] (bigcherry-2) One place for each thing (table B), together with the tool that writes the figures, so that no page is edited twice. From [RUM81](../../completed/patching-radiance-upstream/RUM81.md): remove the hand-drawn files in `models/images/` once each page that shows one has a generated diagram or needs none, and read the new diagrams on both forks in light and dark. Done: `FEATURES.md` and `models/features.md` are removed and links go to `BIGCHERRY_FEATURES.md`; repeated text stands once. The diagrams in `models/images/` stay: the pages that show them have no generated diagram.
3. [x] (bigcherry-2) Home and engine page in the new order (section C). Done.

## Detailed Solution & Technical Design

### A. Wrong or out of date

| Page | What it says | What is true |
|---|---|---|
| Five model pages and three metrics pages, last section "Radiance 2.14.0 candidate" | "Gate E will replace these candidate figures after release" | The release is out and its figures stand above. Delete the section on all eight pages |
| Glimmer | coded exchange "is not included in the measured layout revision" | It is: revision `828949657` has `ts_coded_min` |
| NemoChonk | The table says conversations return from RAM. Further down, "the engine disabled transfers on this layout" | Two statements that exclude each other. Look at the start log of 2140.0.0 and keep the true one |
| NemoChonk | `bc-serve explain` and `serve` with only `--native-config` | Both refuse without `--model-root`, and `serve` needs `--run-dir`. The runbook has the same short form in "Upgrade a custom Flash-Next config" |
| Qwen4 metrics | "the RX 6900 XT cannot start as a Qwen4 helper" | It ran as one on 23 December |
| Config pages of `flashnext-4gpu`, `qwen27b-tp3-long-q8`, `qwen4-tp2-xtx-iq8r` | Gate E figures of 2130.6.0 without saying they are old | Link to the model page instead |
| Five model pages | RAM cache over a model swap, "in current source since 29 December" | Say from which release |
| Engine page | 74 patches, 56 validated | 76 and 58 today. Remove the counts; the catalogue has them |
| `engines/radiance/README.md` | "Upgrading from a 2.4.1 build"; links to three models, one of them without a shipped layout | Remove the section; link to the models overview |
| Features page | Status "no recorded test yet" for settings every release test uses, and records of 2130.10.0 | Take the release from the newest release test, as for the figures |
| `models/features.md` | Compares releases on 2.11.0 with upstream 2.12 | Two upstream versions behind. Rename it as a dated comparison, or bring it to 2.14 |

### B. Said several times

| Text | Stands on | Keep on |
|---|---|---|
| Both figure tables with their paragraphs | home, engine, five models, three metrics | home (one table), model pages (own row). The engine page links |
| "What BigCherry adds", nine points word for word | home and engine page | home |
| "Quick decode is a 128-token completion ... remain unqualified" | the same ten pages | once, beside the release measurements |
| "Full strict loader and manifest integration remains subject to end-to-end qualification" | home, engine page (three times), features | nowhere: it tells a user nothing |
| Limits of long windows and shared cache | home, models overview, every model page | models overview |
| Production changes of 29 December | home, Flash-Next, Glimmer | the changelog; the settings are already in each page's table |
| What a feature is | `FEATURES.md`, `BIGCHERRY_FEATURES.md`, `models/features.md`, `ENHANCEMENTS.md` | `BIGCHERRY_FEATURES.md` for users and `ENHANCEMENTS.md` for patches. Move what only the other two have, then remove them |
| Metrics of a model | model page and metrics page | the metrics page holds older records only |

Three generated notices a page, three different names for one thing (layout, config, preset) and the model names `flashnext` or `qwen27b` beside the full names also slow a reader down. Use **layout** and the full model name everywhere.

### C. Order of the two front pages

**Home:** what BigCherry is (two sentences) · the five models with cards, session length and speed in one table · get started in three lines · what it adds, at most six points · links. The pin, "accepted losses" and the candidate comparison move to the release page.

**Engine page:** choose a model · start it (install, `explain`, `start`, `stop`, with all required options) · features · build · release tests. No figures of its own.

### Order

Step 1 can be done at once. Step 2 touches the same blocks as the release figures tool ([RUM88](RUM88.md)); do it in that pull request or right after it, never before. Step 3 last.

## Code Samples & Guidance



## Files

`README.md`, `GETTING_STARTED.md`, `engines/radiance/README.md`, `docs/reference/README.md`, `docs/reference/engines/radiance/` (README, RUNBOOK, FEATURES, BIGCHERRY_FEATURES and its generator, `models/`).

## Validation

3 January 2027 (AEDT): docs catalogue, docs checks and analysis tests pass; `bc-serve explain qwen4-tp3-iq8r` runs as printed on the engine page with cards hidden (release 2140.9.2); the `start` options were compared with the runbook.

- Documentation and hygiene tests pass; no broken link or anchor.
- Every `bc-serve explain` command on the changed pages is run once as printed, with cards hidden. `serve` and `start` are compared with the program's own list of required options.
- A search for each sentence in table B finds it once.

## Effort & Risk

Text only, no engine change. Risk: links from evidence and plans to a removed page; replace them in the same pull request.

## Standards



## Acceptance Criteria

- [x] Nothing in table A is left.
- [x] The release figures stand on the home page and once for each model, all written by the tool.
- [x] A new reader gets from the home page to a running model with the printed commands alone.
- [x] One user page describes the features, and one page the patches.

## Notes

3 January 2027 (AEDT): steps 2 and 3 by bigcherry-2. Not done: the hand-drawn diagrams stay (see step 2); the new diagrams on the forks were not looked at in light and dark.

2026-12-30. Review by bigcherry-3. Commands and settings were tried on the installed 2140.0.0 without cards.

2026-12-30, step 1 done. NemoChonk's RAM cache works: the start logs of 2.13.0 show it copying, and [RSC44](../run-serving-configuration/RSC44.md) records restored tokens. The sentence about disabled transfers came from a build of 22 December and is corrected. Keeping the cache over a model swap came with 2130.8.0. `models/features.md` is now marked as a comparison of 22 December.

30 December 2026: bigcherry-2 owns steps 2 and 3 and does them with the tool of [RUM88](RUM88.md). The owner asked that the documentation work is not left behind, so it goes ahead of new speed work.

## Change Log

- 2026-12-29T17:37:50.219786+00:00 (created-by): Created by bigcherry-3
- 2027-01-02T17:33:14.775300+00:00 (state-transition): State: pending → completed
