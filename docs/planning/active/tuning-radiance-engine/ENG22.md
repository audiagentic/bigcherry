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

The first decision is whether the 27B benefits from verifying fewer drafts per sequence at the same proposal width. The five production layouts below were checked against Radiance 2.13 on 28 December. Runtime confirmation is pending.

Owner 2026-12-23: use the best drafting method for each model; use upstream features, and patch or enhance them where they fall short; research current techniques, including what other engines do. Aim: more tokens a second at 4 sessions first, then 1 and 8, with no load made worse and the same output distribution. Takes over ENG18's drafting stages (1, and the drafting part of 3 and 4); GLM13 (overlapped drafting) is part of it since 28 December.

## Steps

1. Research (codex-nck13, no cards): per drafter type (DFlash2 block, serial MTP head) the current best methods: variable and per-sequence depth, confidence or acceptance gating, trees, load-aware depth, overlapped drafting and verify, lookup hybrids, drafter placement. Read how other engines do it. Notes go in the team scratch folder outside the repository; this item records only our own description of each method, with no reference to another project or its code.
2. Map (codex-nck13): for each method and each model: upstream option that does it / upstream does part of it / missing. Read the engine source to confirm which drafter types each option acts on; prove it from a start log or counters.
3. Collect the baseline only for the layout under test, paired with its proposed change. Use 4, 1 and 8 clients, predictable and miss-heavy prompts and several seeds. Record ms/step, accepted drafts/step and tokens/s. Separate draft and verify time where available.
4. Screen upstream options, config only, one model at a time, in the order 27B, Glimmer, Flash-Next, Qwen4, NemoChonk.
5. For each gap with a measured or computed gain: design and pseudocode here, lead ok, then a patch or component change, one method a PR.
6. Ship config changes per model; record the chosen method and why in the config comment.

## Detailed Solution & Technical Design

### Production choices on 28 December

| Layout | Current proposal and verification | First upstream comparison | What remains unknown |
|---|---|---|---|
| qwen27b-tp3-long-q8 | DFlash2, 7 drafts alone and 3 from two decoding sequences, hybrid off | Add only `draft-window: adaptive` | Can pruning verification pay for the whole proposed block even when it is already short? Test acceptance gating separately only if repeated misses justify skipping proposals. |
| glimmer15-tp3-iq8r-bf16i8 | DFlash2, 7, hybrid off, block verification | Keep block verification and compare 7 with a shorter block under load via `draft-short-from` if the container declares it | Confirm the short block at bring-up. The older 15-draft result favoured one client and hurt four. All three cards now serve the model, so the idle-card estimate below does not apply. |
| flashnext-4gpu | Serial MTP, ceiling 3, fixed window by default | Compare coupled traversal with adaptive depth, then add load control. Test adaptive window separately against stock. | Does stopping serial rounds save more than the confidence readback costs? Check eight clients for load decisions. The minimum acceptance gate is block-only. |
| qwen4-tp2-xtx-iq8r | DFlash2, 3, hybrid off | Compare adaptive window at the same ceiling | Four drafts did not fit. Check whether shorter verification helps despite fixed proposal cost. Checkpointing the draft window restores state and does not select depth. |
| nemochonk-tp3-xtx | Serial MTP, ceiling 3, adaptive window, coupling on and block verification | Compare with fixed window only if counters or replay suggest a loss | Establish when the shipped controller shortens or skips. Testing adaptive depth would also require changing verification, so use a separate coupled traversal control. |

The scheduler in `core/sched/scheduler.cpp` enables adaptive windows for both kinds. The block drafter proposes the whole block before the cut. In `core/engine_draft.cpp` the serial head can stop early. Its load rule does not choose the DFlash2 cut. The adaptive depth and window controllers exclude each other. Check `core/config.cpp` for coupling and verification constraints. Greedy-only requests cannot establish that a sampled confidence cut ran.

### First comparison

The render-only check of `eng22-arm.sh` on this checkout found exactly one YAML difference between 27B stock and window, the adaptive window setting. Both retain the 7/3 rule. After RSC44, use the same release and checkout layouts for A B B A with short, exclusive timing leases. Reject a pair if slots, cache budget, placement or power differ. Compare matched rounds by load, prompt class, temperature and seed. Check the startup log and changes in verified widths against the stock distribution at the same load. Rejection alone can reduce the number of positions reached. If the counters cannot distinguish shortening from the short block or draining requests, report activation as unresolved.

A null result keeps the 27B setting. It cannot decide another model's choice. The existing harness accepts 27B, Qwen4 and Flash-Next. Before testing Glimmer or NemoChonk add their layout and model keys and verify the rendered difference. Only propose a new selector if measured costs and acceptance show a gap after the upstream trials.

One decision rule for every model: the number of drafts a sequence carries is what maximises accepted tokens per millisecond at the current load. Its inputs are measured at run time (step cost by row count, per-position acceptance of that sequence); no hand-picked thresholds, so prefer upstream modes that learn their costs, and where a threshold option exists (draft-min-accept) derive it from the measured costs or treat that as the enhancement to patch.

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

`layouts/radiance/production/*.yaml`, `tools/lab/radiance/eng22-arm.sh`, `eng22_baseline.py` and `eng22-arms.md` in the same folder. Record results in `docs/evidence` and the affected model page. Read engine sources from the pinned tree. Use managed patches or components only for proven gaps.

## Validation

Smallest disproving test per method before any patch: from recorded per-position acceptance and measured step costs, compute offline what the method would have chosen and the tok/s it implies; drop it if the computed gain is within repeat spread at every load. Card screen only for methods that survive. Stop rule per model: after upstream options and any patch that passed the offline test, stop. Output law must be unchanged.

## Effort & Risk

L. Risks: acceptance depends strongly on the prompt (use several prompts and seeds, compare ms/step and accepted/step); verify shape changed greedy text on Qwen4 and this is unexplained.

## Standards



## Acceptance Criteria

Every shipped model has a recorded choice of drafting method with 1/4/8 numbers; adaptive behaviour is shown to act (counters) wherever configured; no load slower than before; gaps are either patched, or listed with the computed gain that was too small or the reason.

## Notes

Steps 1-2 done card-free (2026-12-23, source reading; nothing launched, so runtime activation is unproven).
- Block drafter: adaptive window does act. It drafts the full block, then each sequence verifies its own prefix, so per-sequence depth already exists and is not a patch. It saves verify rows, not drafting. Adaptive verify widths can change rounding even at temperature 0.
- Block drafter: draft-min-accept and draft-short-from act. draft-depth-load is accepted but does not drive the block cut; that silent no-op should warn or be fed calibrated acceptance and row cost.
- Serial MTP: draft-depth adaptive with draft-depth-load and the adaptive window act; draft-min-accept is ignored. draft-depth adaptive cannot combine with the adaptive window or block verification.
- NemoChonk already ships the adaptive window.
- Screen order: 27B adaptive window against 7/3 short block, then acceptance gating; Glimmer keep 7 at four, investigate a long block alone and short under load; Flash-Next adaptive depth with load control, then adaptive window separately; Qwen4 prove the window changes verified widths; NemoChonk establish what its window does.
- Patch candidates, each needing its offline replay first: more than two block shapes chosen by measured throughput; acceptance gate boundary derived from measured cost; lookup proposals chosen before the step is issued ahead; a separate drafter placement (only if a critical-path bound shows a gain).

The 25 December deferral ended on 28 December. The scripts from #3721 cover the first comparison. No live measurement is implied by the source review.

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
- 2026-12-28T12:59:09.217894+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:notes

## Reviews

- RV9879
