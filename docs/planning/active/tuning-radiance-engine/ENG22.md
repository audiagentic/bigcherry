---
id: ENG22
order: 9
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-22T14:37:54.132438+00:00'
breadth: ''
skill: ''
created-by: bigcherry-1
priority: P1
work: L
---

# Drafting per model: best method for each, upstream features first, patch or extend where they stop short

## Description

**Later.** Set aside on 25 December 2026. Waits for the first screen: the adaptive window on the 27B against its present setting at 1, 4 and 8 clients. Open, but nobody works on it now.

Since 28 December 2026 this item also holds, at the end of the notes: drafting the next step during verification.

Owner 2026-12-23: use the best drafting method for each model; use upstream features, and patch or enhance them where they fall short; research current techniques, including what other engines do. Aim: more tokens a second at 4 sessions first, then 1 and 8, with no load made worse and the same output distribution. Takes over ENG18's drafting stages (1, and the drafting part of 3 and 4); GLM13 (overlapped drafting) is part of it since 28 December.

Today (shipped configs): 27B DFlash2 7 drafts, 3 from two sessions (draft-short-from 2). Qwen4 TP2 DFlash2 fixed 3. Glimmer DFlash2 fixed 7 (15 is 235 vs 193 tok/s alone, 161 vs 310 at four). Flash-Next serial MTP head fixed 3. Qwen4 R9700 sets draft-window adaptive on a DFlash2 container, though upstream help describes that mode for a draft head or prompt lookup: whether it does anything there is unchecked. NemoChonk not reviewed.

Upstream 2.12 already has, mostly unused here: draft-window adaptive (depth 0 option, probes), draft-depth adaptive (serial chain stops on its own confidence), draft-depth-load (per-row depth from measured step cost with several sessions), draft-min-accept, draft-max-lanes, tree drafting above 7, draft-suffix, spec-ngram, draft-verify block/traversal.

## Steps

1. Research (codex-nck13, no cards): per drafter type (DFlash2 block, serial MTP head) the current best methods: variable and per-sequence depth, confidence or acceptance gating, trees, load-aware depth, overlapped drafting and verify, lookup hybrids, drafter placement. Read how other engines do it. Notes go in the team scratch folder outside the repository; this item records only our own description of each method, with no reference to another project or its code.
2. Map (codex-nck13): for each method and each model: upstream option that does it / upstream does part of it / missing. Read the engine source to confirm which drafter types each option acts on; prove it from a start log or counters.
3. Baseline (codex-rum64-212): each shipped model at 1/4/8, predictable and miss-heavy prompts, several seeds: ms/step, accepted/step, tok/s, step split draft vs verify.
4. Screen upstream options, config only, one model at a time, in the order 27B, Glimmer, Flash-Next, Qwen4, NemoChonk.
5. For each gap with a measured or computed gain: design and pseudocode here, lead ok, then a patch or component change, one method a PR.
6. Ship config changes per model; record the chosen method and why in the config comment.

## Detailed Solution & Technical Design

One decision rule for every model: the number of drafts a sequence carries is what maximises accepted tokens per millisecond at the current load. Its inputs are measured at run time (step cost by row count, per-position acceptance of that sequence); no hand-picked thresholds, so prefer upstream modes that learn their costs, and where a threshold option exists (draft-min-accept) derive it from the measured costs or treat that as the enhancement to patch.

Per drafter type, expected first candidates: serial MTP head (Flash-Next): draft-depth adaptive with draft-depth-load, then draft-window adaptive. DFlash2 block (27B, Qwen4, Glimmer): draft-min-accept and draft-short-from today; missing is a choice among more than two widths per sequence, which is the likely patch: a ceiling block whose verify takes only the first k rows, k chosen per sequence.

Default stays as shipped until a screen passes. Failure behaviour: an option the drafter does not support must refuse or log, never silently do nothing; where it is silent, report it in step 2. Changes go through managed patches or our components.

## Code Samples & Guidance

```
# the rule the methods are judged against, per scheduling step
for seq in decoding:
    p[i] = running acceptance at draft position i for seq          # from committed steps
    E[k] = 1 + sum_{i<=k} prod_{j<=i} p[j]                       # tokens if k drafts are verified
choose k[seq] to maximise  sum_seq E[k[seq]] / T(rows = sum_seq (1 + k[seq]), drafter_cost(max k))
    greedy: add one draft to the seq with the best marginal gain while the ratio rises
    T is the measured step time by row count, including the kernel tile each row count opens
if all k == 0: plain step; probe a drafting step every N steps so p and T stay measured
```

```
screen(model, option):
    for load in 4, 1, 8: ABBA, several seeds, predictable and miss-heavy
    pass  = tok/s up beyond repeat spread at some load and down at none
    law   = greedy output equal to baseline, else sampled-law test the option documents
```

## Files

engines/radiance/configs/*.yaml, engines/radiance/patches or components for gaps, docs/evidence for results; engine source read-only: core/engine_draft.cpp, core/sched, core/config.cpp.

## Validation

Smallest disproving test per method before any patch: from recorded per-position acceptance and measured step costs, compute offline what the method would have chosen and the tok/s it implies; drop it if the computed gain is within repeat spread at every load. Card screen only for methods that survive. Stop rule per model: after upstream options and any patch that passed the offline test, stop. Output law must be unchanged.

## Effort & Risk

L. Risks: acceptance depends strongly on the prompt (use several prompts and seeds, compare ms/step and accepted/step); verify shape changed greedy text on Qwen4 and this is unexplained.

## Standards



## Acceptance Criteria

Every shipped model has a recorded choice of drafting method with 1/4/8 numbers; adaptive behaviour is shown to act (counters) wherever configured; no load slower than before; gaps are either patched, or listed with the computed gain that was too small or the reason.

## Notes

Steps 1-2 done card-free (2026-12-23, source reading; nothing launched, so runtime activation is unproven).
- Block drafter: adaptive window does act. It drafts the full block, then each sequence verifies its own prefix, so per-sequence depth already exists and is not a patch. It saves verify rows, not drafting. The earlier statement in the description that it may not apply to DFlash2 is wrong. Adaptive verify widths can change rounding even at temperature 0.
- Block drafter: draft-min-accept and draft-short-from act. draft-depth-load is accepted but does not drive the block cut; that silent no-op should warn or be fed calibrated acceptance and row cost.
- Serial MTP: draft-depth adaptive with draft-depth-load and the adaptive window act; draft-min-accept is ignored. draft-depth adaptive cannot combine with the adaptive window or block verification.
- NemoChonk already ships the adaptive window.
- Screen order: 27B adaptive window against 7/3 short block, then acceptance gating; Glimmer keep 7 at four, investigate a long block alone and short under load; Flash-Next adaptive depth with load control, then adaptive window separately; Qwen4 prove the window changes verified widths; NemoChonk establish what its window does.
- Patch candidates, each needing its offline replay first: more than two block shapes chosen by measured throughput; acceptance gate boundary derived from measured cost; lookup proposals chosen before the step is issued ahead; a separate drafter placement (only if a critical-path bound shows a gain).

2026-12-25, parked. Steps 1 and 2 are done and the scripts exist (#3721). One remaining step: the first screen, the adaptive window on the 27B against its present setting at 1, 4 and 8 clients; bigcherry-4. No gain on the 27B closes the item with today's settings as the choice for each model. Glimmer's shorter drafts are measured in GLM15.

## Taken over on 28 December 2026: drafting the next step during verification (GLM13)

- **Idea:** on two-card Glimmer the idle R9700 drafts the next block while the XTX cards still verify this one.
- **Known:** with perfect overlap the gain is 12.6, 13.1 and 12.9 % at one, four and eight clients. All seven drafts are accepted in 50 to 53 % of the blocks, and one of the three most common lengths fits in 79 to 83 %. The drafter needs five inner states of the model for each accepted token, and those do not exist before verification ends. So nothing can be built today.
- **Left:** traces that keep the order of draft, correction and accepted tokens, then an exact replay. Guessed state is never written to the cache, and a stale draft is dropped on cancel, slot reuse or a change of width.
- **Gates:** the same output distribution, no loss of acceptance that eats the gain, one and eight clients not slower.
- **Resume:** this item's screens record such traces for Glimmer, or upstream hands over the states early. This does not hold up the closing of the rest: if only this part is left, close with the bound as the answer and note it for the next upstream bump.

## Change Log

- 2026-12-22T14:37:54.132438+00:00 (created-by): Created by bigcherry-1
- 2026-12-22T14:38:15.347953+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-22T18:28:28.012683+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.358950+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.395492+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:12.914026+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.585013+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:53:47.969682+00:00 (updated-by): Updated: order=9
