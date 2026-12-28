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

Glimmer is first. Test whether switching from seven to three drafts when two or more sequences decode saves enough verification time to offset fewer accepted drafts. Use the existing engine controls before considering extensions.

Owner 2026-12-23: use the best drafting method for each model; use upstream features, and patch or enhance them where they fall short; research current techniques, including what other engines do. Aim: more tokens a second at 4 sessions first, then 1 and 8, with no load made worse and the same output distribution. Takes over ENG18's drafting stages (1, and the drafting part of 3 and 4); GLM13 (overlapped drafting) is part of it since 28 December.

## Steps

1. Research (codex-nck13, no cards): per drafter type (DFlash2 block, serial MTP head) the current best methods: variable and per-sequence depth, confidence or acceptance gating, trees, load-aware depth, overlapped drafting and verify, lookup hybrids, drafter placement. Read how other engines do it. Notes go in the team scratch folder outside the repository; this item records only our own description of each method, with no reference to another project or its code.
2. Map (codex-nck13): for each method and each model: upstream option that does it / upstream does part of it / missing. Read the engine source to confirm which drafter types each option acts on; prove it from a start log or counters.
3. Collect the baseline only for the layout under test, paired with its proposed change. Use 4, 1 and 8 clients, predictable and miss-heavy prompts and several seeds. Record ms/step, accepted drafts/step and tokens/s. Separate draft and verify time where available.
4. Start with Glimmer, then Flash-Next, the 27B and Qwen4. Screen each candidate from stock counters before starting a second arm. NemoChonk is decided.
5. For each gap with a measured or computed gain: design and pseudocode here, lead ok, then a patch or component change, one method a PR.
6. Ship config changes per model; record the chosen method and why in the config comment.

## Detailed Solution & Technical Design

### Production choices and evidence

These are the five current layouts on Radiance 2.13. Prior measurements guide the order. Check any proposed change on the current layout before shipping it.

| Layout and status | Shipped | Evidence and remaining question |
|---|---|---|
| glimmer15-tp3-iq8r-bf16i8 · Test first | DFlash2, 7, hybrid off, block verification | On two XTXs, 15 vs 7 gave 235 vs 193 tokens/s alone and 161 vs 310 at four. On three cards test only `draft-short-from: 2`. The short block in `arch/museglimmer/museglimmer.cpp` gives three drafts plus the input row. If eight clients gain and four lose, try switching from five clients. Consider 15 alone with short blocks under load later. The idle card assumed by GLM13 below now serves the model. |
| flashnext-4gpu · Test | Serial MTP, 3 | [November measurements](../../../evidence/2026-11-20-eng05-mtp-depth/README.md) found no gain from the adaptive window at ceiling 4 and a loss at 5. Fixed 4 beat 3 by 4.5% alone and 9.5% at 256K, tied at six and did no better at eight. Test whether the load controller with ceiling 4 keeps four alone and cuts to three under load. Its default load threshold is five sequences. Check actual rounds at four and eight. |
| qwen27b-tp3-long-q8 · Test only on a signal | DFlash2, 7 alone and 3 from two, hybrid off | [December measurements](../../../evidence/2026-12-09-eng18-drafting/README.md) at eight clients gave 393 tokens/s with seven fixed, 396 with adaptive window and depth zero, and 626 with the short block. The acceptance gate at 2.0 gave 65 alone and 330 at eight. Leave it out. Only the window on top of the shipped 7/3 remains open. |
| qwen4-tp2-xtx-iq8r · Test only on a signal | DFlash2, 3, hybrid off | Four drafts did not fit. The adaptive window can reduce verification while still paying for three proposals. Checkpointing the draft window restores state independently. |
| nemochonk-tp3-xtx · Decided | Serial MTP, 3, adaptive window, coupling on and block verification | [22 December](../../../evidence/2026-12-22-nemochonk/adaptive.md) found 3.00/2.10/1.33 mean verified drafts at 1/4/8 clients. With the wider kernel, greedy throughput was 186/360/471 against fixed 185/346/416 tokens/s. Sampled solo was 1.8% lower. Ceiling 5 did no better. Keep adaptive at 3. No run. |

The scheduler in `core/sched/scheduler.cpp` enables adaptive windows for both kinds. The block drafter proposes the whole block before the cut. In `core/engine_draft.cpp` the serial head can stop early. Its load rule does not choose the DFlash2 cut. The adaptive depth and window controllers exclude each other. Check `core/config.cpp` for coupling and verification constraints. Greedy-only requests cannot establish that a sampled confidence cut ran.

### Screen before changing settings

After RSC44 use one stock start per candidate, with repeated matched rounds at 4, 1 and 8 clients. Keep prompt classes and sampling modes separate. Use per-position reached and accepted counts to estimate yield at each shorter depth. For Glimmer the break-even time at three drafts is the stock step time multiplied by E[3]/E[7]. Compare with measured costs at the corresponding row count. Use the same layout and load. If a cost or a fourth proposal is unobserved, report the missing input and use comparable prior measurements where available. Never extrapolate a fourth acceptance probability from three positions.

Run B only where the projected gain exceeds control spread. Complete B A only on a signal from A B. Keep the build, power, placement, slots and cache budget fixed. Check the short block in the start log. A screen permits a comparison, never a production change by itself.

For adaptive windows use the share of `draft_metrics.verify_depth_counts` below the active ceiling, excluding final partial steps. On the 27B depths 4–6 alone or 1–2 with several active sequences prove cuts. Stock may omit the counter. A fall in positions reached alone can be caused by rejection.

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
    A = stock_rounds(loads=[4, 1, 8], prompts=[pattern, creative], seeds=[7, 41, 101])
    if no projected gain above repeat spread: return keep_stock
    B = matched_rounds(option)
    if signal(A, B): repeat in reverse order
    else: return keep_stock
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
- The December screen order is superseded by the production table above.
- Patch candidates, each needing its offline replay first: more than two block shapes chosen by measured throughput; acceptance gate boundary derived from measured cost; lookup proposals chosen before the step is issued ahead; a separate drafter placement (only if a critical-path bound shows a gain).

The 25 December deferral ended on 28 December. The scripts from #3721 now include the Glimmer short block and the Flash-Next four-draft ceiling. No live measurement is implied by the source review.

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
- 2026-12-28T13:03:15.723026+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples

## Reviews

- RV9879
- RV9880
