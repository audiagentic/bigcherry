---
id: RUM81
order: 1
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T10:23:49.359490+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P1
work: M
---

# Front page, model pages and layouts on the public Radiance forks

## Description

Both forks (the new host and its GitHub mirror) describe BigCherry Radiance: in the About text and on the front page.
From there a reader reaches pages for the models we focus on, our layouts as diagrams, and current measurements. The
text is kept once, in bigcherry; the publish job copies it into the fork.

Answers of 29 December 2026 (relayed by bigcherry-1):

1. Our own README replaces upstream's, with a link to theirs.
2. One layout for each model we test: our best, in production or tested and better, with the figures behind it. Drawn
   and described generically: no internal layout names, machine names or paths; cards and local setup in plain words.
3. A detailed page on our all-reduce work without P2P, useful to others in that position.
4. Features in groups.

Drafted 29 December 2026 by bigcherry-3. Hand-written drafts were in `<dev-root>/tmp/bigcherry/fork-pages/` (`pages/`, `without-p2p.md`, `draft.py`); scratch there is removed after 7 days unused, so they go into the branch of the first step that uses them.

## Steps

1. [x] Both hosts draw Mermaid (bigcherry-2, 29 December): GitHub renders it; the new host has it enabled, with at most 50,000
   characters a diagram. How ours look is checked at the first publish (step 7).
2. [x] Generator: diagram, settings, features and figures blocks; the name check; `--check` in CI. The old SVG files go.
3. [x] Hand-written parts: front page, five model pages, the P2P page. All drafted: `pages/`, `without-p2p.md`; `draft.py` shows how settings and figures are filled in. Internal model pages lose the duplicated tables.
4. [x] Feature groups are in the catalogue (#4066). Left: move what only `models/features.md` has into the catalogue, or drop it (with codex-rum64-212).
5. [x] Publisher: public folder, README replaced, About on both hosts, About check in the watch.
6. [x] `ENGINE_FORK.md` and `PIN_BUMP.md`: one command regenerates the pages.
7. [x] Publish with the next release and read every page on both hosts.
8. [x] No manual step between a measurement and the pages (owner, 29 December): the publisher builds the figure, settings, feature and table blocks from the release's own layouts and results (in step 5); the comparison gate writes the release number into each result, which replaces the hand-kept hash list; the release pull request names, as a warning, each model with no result for its current settings. The last two follow the 2.14.0 release.
9. [x] The forks follow main (owner, 29 December). Every merge that changes what a fork shows is generated and pushed, on both hosts, to the version branch of the pinned upstream release (`bc/vX.Y.Z`); a bump starts the next branch and the older one stays. The default branch stays the newest numbered branch. No separate main branch. Releases stay as tags, with their bundles. Before a push, the generated tree is built once with `bigcherry/build.sh` for gfx1201, gfx1100 and gfx1030; a failure pushes nothing. Pull request #4074; reviewed before it is switched on. 30 December (owner): the build is skipped when only Markdown pages and `publication.json` differ from the branch tip, and code changes build the three card families side by side.

Steps 2 to 6 are one PR. Suggested split: a Codex session for 2 and 5, codex-rum64-212 for 4, bigcherry-2 for 6,
bigcherry-3 for 3 and the review. Nothing needs a card.

## Detailed Solution & Technical Design

### What is there today

| Part | State | Gap |
| --- | --- | --- |
| About, GitHub | Our text | none |
| About, new host | "Read-only copy of codeberg.org/…" | wrong text; default branch `main` |
| Front page of the release branch | our section above upstream's README, links to the feature page | no models, layouts or figures; the text sits inside `engine_fork.py` |
| Model pages | exist in bigcherry for all five production models | not published; they mix the current state with history |
| Layout pages | 17 pages, settings table generated from the layout file | Glimmer and NemoChonk have none; not published |
| Diagrams | 17 SVG files, no generator | already out of date: Flash-Next's still names the ranking it used before `flashnext-rum57` |
| Figures | tables typed by hand, twice (model page and metrics page) | they show 2130.8.0; the 2130.9.0 results are in `comparison_gate.jsonl` |

The default branch of the new host is handled by #4059 already and is not part of this plan.

### Design

**A public folder of its own.** `docs/public/radiance/` in bigcherry holds what the fork shows. An earlier version of this
draft reused the internal model pages; answer 2 rules that out, since those pages are built around layout names and
evidence paths. To avoid two copies of the same facts, the figures and features tables leave the internal model pages,
which link to the public page and keep history, trials and settings.

| Page | Content |
| --- | --- |
| `README.md` | front page: what it is, five models, feature groups, build, link to upstream |
| `models/<model>.md` (5) | what it is, cards, diagram, settings, features on, figures, limits |
| `without-p2p.md` | the all-reduce page |
| `features.md` | the generated feature page, in groups |

**Written by hand:** what the model is, why this layout, limits, the P2P page.
**Generated into marked blocks:** diagram, settings, features switched on, figures.

| Block | Source |
| --- | --- |
| Diagram and settings | the layout file; its name is never printed |
| Features switched on | the catalogue behind the feature page (`feature_page.py`) |
| Figures | newest passed `speed` record **with the settings of today's layout file** in `comparison_gate.jsonl` |

**Look: clear and calm** (owner, 29 December: pretty, but not over the top).

- Every model page has the same order: one-sentence summary, diagram, figures, settings, features, limits.
- Clear headings, short paragraphs, tables with few columns and figures aligned right.
- One diagram style everywhere: a box a card with its role and main content, main memory as one shape, plain arrows. No
  more than two colours (runs the model, helps), and each box also says its role in words. It must read well in the
  light and dark themes of both hosts.
- No badges, emoji, banners, logos or animated images. No bold beyond headings and table terms.
- The front page fits about two screens; detail is one click away.
- Step 7 looks at every page on both hosts, light and dark, wide and phone width.

**The layout for each model** is named once, in a small table the generator reads. Today the production layout is the
best tested one for all five:

| Model | Cards | Why this one |
| --- | --- | --- |
| Qwen3.8-27B | 2 x RX 7900 XTX + R9700 | faster than the two XTX at 6 and 8 clients (+16 %, +13 %, exact exchange, November) |
| Qwen3.8-Flash-Next | R9700, helpers 2 x RX 7900 XTX + RX 6900 XT | the two XTX as engine read a 32K prompt about 22 % slower |
| Qwen4-35B-A3B | 2 x RX 7900 XTX | the variants with a helper or a third card measured slower |
| Muse Glimmer 1.5 30B | 2 x RX 7900 XTX + R9700 | 55 % more shared cache than two XTX. the coded exchange adds 2.5 and 6.0 % in one test |
| NemoChonk Nano 95B-A7B | 2 x RX 7900 XTX + R9700 | helper variants measured slower or less accurate |

Qwen3.6-35B-A3B has no layout of ours and gets no page.

**Records must match the settings.** The gate's own settings key decides. Records of Glimmer and Flash-Next with today's
settings exist (2130.10.0 and the 2.14.0 runs). If no record matches, the page keeps the last published figures with
their date and the check asks for a run.

**A name check.** The generator refuses a public page that contains a layout file name, a plan or patch id, a path of our
machines or a private term. Links to bigcherry go to the release's start page only, because deeper addresses contain
those names.

**Feature groups** (field `group` in the catalogue; a feature without a group fails the check):

| Group | Features |
| --- | --- |
| Splitting across cards | several cards as one engine; uneven work shares; expert shares by card; pipelined prompt reading |
| Without P2P | card-to-card exchange, with a link to the page |
| Experts and helpers | helper cards; helpers sum their results; helper prequeue; placement by use; moves while serving; grouped expert loading; paired down projection |
| Cache and sessions | cache format; sessions and context length; conversations in host memory; reuse of repeated text; sparse index in host memory |
| Drafting | drafting; own draft head; DFlash2; adaptive depth; from text already written; turns itself off |
| Serving and operations | replies while a prompt is read; power; image encoder place; image size; tools and thinking; restart and drain; usage records; launch checks; diagnostics |
| Kernels and KV formats | kernel choice by card; sparse attention selection; kernel comparison after updates |

The cache format fits two groups; it goes under Cache and sessions, and the last group becomes "Kernels".

**Diagrams are Mermaid text, not SVG files.** Both hosts should draw it, it can be read in a diff, and a short function can
write it. The 17 SVG files then go. Mermaid gives less control over the look; that is the price. Both hosts support it.

**Figures say what they are.** Each row names its release, date and power profile. The records are taken at stock power,
while production now uses the efficient profile, so the page says so. A layout that was not run again keeps its older
release in the row. Only results of our own runs appear; no comparison with upstream or other engines.

**What the publisher copies.** The whole public folder at the release tag: `README.md` to the root of the branch, the
rest to `bigcherry/docs/`. Links between pages stay inside the fork. The private-text scan covers them. The layout files
stay out of the fork; each model page shows the settings as an example with a placeholder for the model path.

**Our README replaces upstream's.** The check changes from "upstream's text below ours is unchanged" to "README.md is
exactly the page in bigcherry, and nothing else outside our folder changed". The page says in its first lines that this is
a modified build, credits upstream and links to its README at the matching version tag. LICENSE and NOTICE stay as they
are. Upstream 2.14.0 no longer links into its README from its
other documents, so no heading has to be kept. The text moves out of `engine_fork.py`; only release, upstream version and GPU targets are filled in.

**About.** One text without version numbers in `engine.toml` (`[fork] about`), so it does not need changing at a
release. Proposed:

> BigCherry Radiance: the Radiance inference server for AMD GPUs with our kernels, mixed-card layouts, KV cache and
> scheduling. Generated from audiagentic/bigcherry; send changes there.

The publish job sets it on both hosts, in the same step that sets the default branch (#4059): the new host with its own
token, GitHub with `RADIANCE_GITHUB_ADMIN_TOKEN`, which the owner added on 29 December. It writes only when the text
differs. The token stays limited to `main` and to that one call. No further credential is needed. The daily watch
reports a difference on either host.

### When readers see it

The fork changes only when a release is published. The pages therefore appear with the next release (the 2.14.0 release; 2130.10.0 has already gone out without them). The comparison gate runs before a release, so its figures can be committed first and the page shows
the figures of the release it comes with. The two About texts do not depend on a release and can be corrected now.

## Code Samples & Guidance



## Files

`docs/public/radiance/` (new), the fork publisher (`tools/bigcherry/release/engine_fork*.py`), `engines/radiance/engine.toml`, the feature catalogue, `docs/reference/build/ENGINE_FORK.md`, `PIN_BUMP.md`.

## Validation

- `--check` fails when a layout file or a record changes and its page does not.
- The name check rejects a page with a planted layout name, plan id, path or private term.
- A generated fork tree has no broken relative link.
- Outside `bigcherry/` only the patched files and README.md differ from upstream.
- Every figure on the P2P page is traced to its record in the review.
- After publishing, both hosts show the same pages, diagrams and About text.

## Effort & Risk

Medium. Risks: a public page leaking an internal name (the name check and the private-text scan); figures that do not match the settings shown (the settings key decides); pages drifting from layouts (`--check` in CI); Mermaid gives less control over the look.

## Standards



## Acceptance Criteria

From either host's front page a reader finds, within two clicks, each of the five models with its diagram and figures that
name release, date and power, the grouped features, and the P2P page. A layout change updates the public page without
anyone typing it twice.

## Notes

30 December 2026, later: the owner turned off compiling the forks until there is a single build path. The follow run
generates, checks and publishes; step 9's build and its page-only skip are removed. "Radiance fork build" remains as a
manual check.

30 December 2026, closed. Both hosts stand on the same commit of `bc/v2.14.0`, with the same About text and default branch. The front page links to the five model pages, the grouped features and the page on work without P2P; each model page has its diagram and its figures with release, date and power. No link inside the pages is broken and no plan id or path of ours is in them. The branch follows main; with many merges in a row it can be up to about an hour and a half behind, because one build runs at a time.

Handed over: the hand-drawn SVG files and `models/features.md` go with [RUM89](../../active/patching-radiance-upstream/RUM89.md) step 2. The look of the diagrams in light and dark themes is judged there too, with the new drawings the lead is preparing. Records written by the runs themselves are [RUM88](../../active/patching-radiance-upstream/RUM88.md) step 7.

## Change Log

- 2026-12-29T10:23:49.359490+00:00 (created-by): Created by bigcherry-2
- 2026-12-30T01:33:30.502197+00:00 (state-transition): State: pending → completed
