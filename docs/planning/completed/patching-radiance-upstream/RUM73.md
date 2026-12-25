---
id: RUM73
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-24T03:34:40.482681+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P1
---

# Bump Radiance to 2.13.0 (ABI 53) after release 2121.3.0

## Description

Move the pin from 2.12.1 (60883f88) to v2.13.0 (fdf733d9307ee462d1ac270973b7b7c18fde8609, ABI 53): 232 files, +14210/-1788, one squash commit.

**Decision proposed:** bump, after release 2121.3.0 is out. The port is small and one upstream change is a correctness fix for an INT8 cache kernel that two of our R9700 layouts probably use. The bump brings no expected speed gain on our layouts.

**Result of the card-free triage (2026-12-24):**

- All four patched sources were applied to 2.13.0 without writing. In the production source, 47 of 50 patches fit unchanged. Five edits in three patches do not.
- One more patch applies but should not compile: rad0101 includes `arch/rad_expert_split.h`, which upstream moved to `abi/`. rad0126 has the same include. Triage does not see this.
- Native rewrites: no drift. Owned kernels tracked in `origins.toml`: all three origins unchanged.
- Eight `component.toml` files state ABI 52 by hand.

Nothing was compiled or run on a card.

### What upstream changed that matters to us

| Change | Effect on us |
|---|---|
| `r4d_attn_qsa_pair_i8.hip`: an overflow in half precision and reads of unwritten cache slots fixed (wrong values, possibly NaN) | Used by the head-256 INT8 attention row on the R9700 for steps of 32 rows or more. `qwen4-r9700-iq4r` and `flashnext-r9700` probably select it; not yet proven. Main reason to bump |
| NemoChonk takes an uneven expert split, 8 cards, and checks the split at start | The expert part of rad0126 can go. Upstream still refuses 3 cards, so the rest stays |
| `per-card-budget` (off by default): a larger card keeps more experts in VRAM under an uneven split | Later test on `nemochonk-tp3-xtx` and `qwen4-tp2-xtx-iq8r`. It does not replace rad0029, which is for dense models |
| Vision tower in host RAM is pinned once and shared by the ranks | Less host RAM on multi-card layouts. Our memory plan (rad0011) and the bc-serve host pool sum must not count it twice |
| Step time is now counted from the start of the step, including cache reclaim | Old and new ms per step are not comparable. Compare tokens/s and wall time |
| A card's queues and kernel code are freed when its last engine leaves | Useful for model swaps (RSC38) |
| Faster IQ8R/IQR loading on the XTX | Shorter starts, unmeasured |
| `--kld-progress` | A KL run can be stopped early |

### What does not help

- `r4d_nemochonk_elem_bf16` (wider read at group 256): our three-card NemoChonk requires group 128 (rad0126 refuses anything else).
- `r3d_gemm_w4a8_skinny`: none of our containers has that encoding.
- `logits_gemm_bf16_verify`: only for a bf16 head on the XTX; the graph check below shows whether a layout has one.
- Coded two-shot exchange: 4 and 8 ranks only.
- Glimmer: the head shared with the drafter is one card only. The tool-choice grammar fix is useful.
- Qwen4: only hooks for another decision head.

## Steps

Owners are proposals; the lead assigns.

1. **Port, card-free** (codex-rum64-212, S). Can start now on its own branch, from main after #3674 merges or is put off, because both edit the same component files.
   - rad0048: anchor the probe field on `} RadArchProbe;` only, so the next added field does not break it.
   - rad0082: delete scheduler edits 4 and 5. They only replace upstream's inline tests with our helper functions; behaviour is the same. Keep upstream's new block, and check `s.exporting` (upstream now skips exporting sequences, our helper does not).
   - rad0126: replace the world and equal-experts edits, drop our expert window and use upstream's; keep the group 128, GDP, dense and MTP parts. Keep the check on every rank before the first exchange.
   - rad0101, rad0126: include `<rad_expert_split.h>`.
   - ABI 53 in the eight component files (automated by RUM60 reduction 3).
2. **Review what applies but may mean something else** (bigcherry-3, S), against the ported tree: rad0036 with the new decode hold and one-time reclaim; rad0011 with the new host pool sums; rad0114 with the freed queues; the `libr3d-bc` router row with the optional `logit_bias`; `shadows.toml` and `gfx11-not-built.toml` for new rows.
3. **Compile and card-free gates** (codex-rum64-212): `patch-compose-check`, component tests, full card-free suite, `explain` for every shipped config.
4. **Graph listing** of every shipped layout on old and new. Any row that changes is listed with its reason. This also settles whether the repaired attention kernel is used.
5. **One `pin-bump` run**, after one merge of main. No other merge of main into the branch until it passes.
6. **One card window** (bigcherry-4), see Validation.
7. Merge, `pin-release`, install, Gate E. The fork update for this release is the first test of the automatic path (RUM70).

## Detailed Solution & Technical Design

### Order with the work in flight

| Work | Order |
|---|---|
| 2121.3.0 (#3651) and its fork publish | First. They do not wait for 2.13.0 |
| #3632 (512K contexts, 8 sessions) | First. Its card runs stay on 2.12.1, so that one change is measured at a time |
| #3674 (18 experimental rows moved out) | Before the port if it is ready, otherwise after the bump merges. Not during |
| #3679 (test home for experimental kernels) | Independent; rerun its graph check after the bump |
| #3677 | Before, it changes the unit test bound used in the kernel replay |
| KSR12, GLM15 card runs | May go on; results on 2.12.1 stay valid as the old arm |

### Risk by area

- Scheduler: the new decode hold needs cache streaming. No shipped layout uses it, so no change is expected. Check that the held-decode counter stays 0 in the 8-client runs.
- Collectives: `r4d_ar_twoshot_Nrank_exact.hip` changed around our three-rank patches (rad0021, 0032, 0033). The edits fit, but the three-card runs are the proof.
- `r4d_moe_iqr.hip` was restructured and is shared with our IQR rows. Compare compiled kernels old against new; replay those that differ.

## Code Samples & Guidance



## Files

`engines/radiance/recipes.toml`, eight `engines/radiance/components/*/component.toml`, patches rad0048, rad0082, rad0101, rad0126, generated release records.

## Validation

Card-free: all four sources apply and compile; component tests; full suite; every shipped config explained; graph listing compared.

Cards, old release against the new build, A B B A, same session:

1. Kernel replay of the units whose compiled code differs, on an XTX and the R9700. The attention unit with 32 or more rows and recycled, unwritten slots: the old build must fail and the new one pass.
2. 27B: KL against the stored reference; tokens/s at 1 and 6 clients; long prefill.
3. `qwen4-r9700-iq4r` and `flashnext-r9700`: long prompts, answers compared, no NaN; tokens/s.
4. `nemochonk-tp3-xtx`: start with the same expert split, same greedy text with drafting off, tokens/s.
5. `flashnext-4gpu` and `glimmer15-tp2-xtx-iq8r`: tokens/s at 1 and 8 clients.
6. Host RAM and VRAM plan of each, old against new.

Gate E on the installed release.

Additional checks from the port review of `c026029ea` for the leased card window

- On NemoChonk TP3, compare an image request, generated output and wall-clock tokens/s with the 2.12.1 control using the same input and expert split.
- On Flash-Next four-card, compare matched long prompts on both builds. Record whether the engine logs `prefill ring: skipped` for either arm, along with prefill wall time and output.
- On Glimmer TP3, compare the same image request across builds. Record output and memory use.

## Effort & Risk

Port small. The risk is in what applies without error but behaves differently (step 2) and in repeated `pin-bump` runs; see RUM60, "Reducing the cost of a bump".

## Standards



## Acceptance Criteria

- No layout is slower than the old arms' spread in tokens/s.
- KL of the 27B is unchanged, or the difference is explained by a named kernel.
- The attention kernel question is answered with the graph listing.
- The bump record states the figures that RUM60 collects per bump: patches repaired, `pin-bump` runs and stops with their causes, hours from start to merge.

## Notes

Triage output and the trial application were made on 2026-12-24 with main at ebb320e04. Repeat `pin-triage` when the port starts.

Superseded as a release target. The ABI 53 port merged in #3731. The 27B check recorded KL mean 0.000977 and top-1 agreement 0.97840. RUM76 addressed the long-prompt loan regression in rad0136 (#3768), shipped in 2130.1.0 (#3739) with Gate E recorded in #3769. Use that release for the remaining comparisons. RUM60 carries the port audit including the INT8 graph question. RUM77 owns both matched performance comparisons. This disposition makes no claim that every layout met the original spread criterion.

## Change Log

- 2026-12-24T03:34:40.482681+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T03:35:24.304388+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T06:37:27.427099+00:00 (updated-by): Updated: section:validation
- 2026-12-25T10:23:26.733540+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:23:30.447901+00:00 (state-transition): State: pending → superseded
- 2026-12-25T10:29:00.437189+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:29:45.513432+00:00 (updated-by): Updated: section:notes
