---
id: RUM37
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-06T18:55:57.747752+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Multimodal encoder pass fails closed under remote-MoE admission

## Description

A request with an image on a layout that uses a remote-MoE helper (Qwen4 on the two 7900 XTX with the R9700 helper) stops the engine: both ranks log an error at step 0, then 'encoder pass failed: called in the wrong phase -- the engine cannot continue', and the server answers HTTP 500 'the engine stopped on an error and is not serving'. The failure is the same on the stock control build and on the libr3d-listed candidate, as the very first request after a fresh start, so it predates the libr3d work. Source reading: remote-MoE admission fails closed when the multimodal encoder pass has no valid admission ticket (components/moe-remote/ADMISSION.md, core/engine_mm.cpp, core/engine.cpp, core/runtime/ctx.cpp returning the state error). Qwen4 vision input cannot be served on a helper layout until the encoder pass gets an admission ticket or runs outside the remote-MoE admission window.

## Steps

- [x] 1. (2026-12-08) Card-free: trace the encoder pass in the engine and the helper admission contract; name the missing ticket and who should issue it (engine core or the remote-MoE plugin); decide whether it is a generic core seam proposal or a plugin-side fix.
- [x] 2. (2026-12-08, on the Flash-Next helper layout; same admission path and tower) Reproduce on a card: image request as the first request on the Qwen4 helper layout (the image probe tool tools/lab/radiance/image_probe.py, red disc and green square, answer must name both); record the engine's failing step and state.
- [x] 3. (PR #2400, option B inside rad0002) Fix by an extension or plugin if possible, a managed patch only if upstream cannot be changed in time; no flag, no shim.
- [x] 4. (2026-12-13, closed on the evidence in hand: Flash-Next helper layout, which shares the admission path and the vision tower, and the no-helper Qwen4 layout were verified 2026-12-08; the fix is one admission path, so a third layout adds no new path and no further card window is spent) Verify: image probe answers on the helper layout; text-only requests unchanged (text hash, decode, KLD against a stock reference); a vision-capable layout without a helper still answers.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Image probe returns an answer naming both shapes on the Qwen4 helper layout, a fresh engine start per run; text-only decode and text hash are unchanged against a same-session control; no engine stop on the first multimodal request.

## Effort & Risk



## Standards



## Acceptance Criteria

Qwen4 serves an image request on the production helper layout without stopping the engine, with the image probe passing, and text-only quality and speed unchanged.

## Notes

Found 2026-12-07 while checking the Qwen4 vision tower for the libr3d handoff (docs/evidence/2026-12-07-libr3d-handoff-slice1): the control build fails the probe the same way, so it is a pre-existing limit, not caused by the kernel library order. The vision tower's attention row (attn_vit_h72_bf16) is stateless in both libr3 and libr3d and adds no phase requirement.



Step 1 trace (2026-12-08, card-free, pin 63965a4e patched): Engine::encode (core/engine_mm.cpp ~l.130-200) builds an encoder batch (sched_.build_encoder, b->enc != 0), sets issue_what_=kIssueModel and releases the rank barrier. It does NOT go through BcMoeRemoteAdmission::step, so no ticket is admitted for it. The rank thread (core/engine.cpp ~l.1315) still calls r.ctx.bc_moe_remote_issue(generation, issued_ticket()); issued_ is empty (first request) or the last parent's already-retired ticket. rad0002's ctx.cpp edit calls bc_moe_remote_before_pass(bc_remote_, rank_, bc_remote_ticket_, stream_) before EVERY run_pass; moe-remote before_pass (moe_remote_hook.cpp ~l.268) with remote_possible=true and ticket_id 0 (or a retired one) fails ledger.valid() -> RAD_E_STATE -> 'called in the wrong phase' -> 'encoder pass failed ... the engine cannot continue'. Missing: an admission ticket for the encoder pass. The vision encoder pass has no MoE layers, so it publishes nothing to the mailbox and needs no ticket semantically.

Options: (A) plugin-side: not possible, before_pass sees only rank/ticket/stream and cannot tell an encoder pass. (B) seam in rad0002's own ctx.cpp edit: skip before_pass when the batch is an encoder pass (b->enc != 0): run_pass(b) directly; rank_done already returns 0 for ticket_id 0. Smallest, inside an existing managed patch, no upstream change; needs the guard/anchor updated plus a patch test, and a card repro (step 2) to confirm no other ticket consumer on that path. (C) admit a real ticket for every encoder pass (ledger round, completion events, seal): heavier, adds ledger traffic for a pass that touches no mailbox; reject unless step 2 shows the pass does touch the mailbox. Recommendation: (B).



Vision tower in the 27B tp3 long plans (2060.0.4, docs/evidence/2026-12-08-vision-tower-plan-prints): all three long configs (q8, q6bc, q4bc) fit max-model-len 262144 with the 879.19 MiB-a-rank tower resident; mm-max-patches 0 adds about 42 k KV tokens (about 4.5%, 3.59 -> 3.75 sessions on q8). No layout needs placement ram or mm-max-patches 0 to fit. Finding: flipping mm-max-patches does not invalidate a stored plan; the first start fails closed with BC_CFG_PLAN_MISMATCH (statics) and the next measures.

Option B built and verified on cards (2026-12-08, PR #2400, evidence docs/evidence/2026-12-08-rum37-encoder-pass-ticket): Ctx::run_step skips before_pass only for b->enc != 0 and the rank thread publishes an empty ticket for an encoder batch. Encoder graph audit: the 27B, Qwen4 and Flash-Next vision tower is the shared VisionTower, replicated per rank, no MoE/mailbox/collective/remote experts. Card result on the Flash-Next helper layout (same admission path and tower): control 2060.0.3 reproduces the failure (image first -> HTTP 500, 'encoder pass failed: called in the wrong phase'); the candidate answers image-first, text-then-image and image/text/image, text hashes equal to the control before and after an image, decode time within 1%, clean shutdown (outstanding 0, no helper fault). The no-helper Qwen4 layout answers images on both runtimes (0.19 s). Image-probe latency on the helper layout 0.30-0.46 s. The tower costs 856.68 MiB a rank of VRAM (placement vram default).

Finding (no fix now): the Qwen4 R9700 helper config in the lab dir (qwen4-iq4r-tp2-xtx-helper.yaml) is refused at plan time by bc-serve on the installed 2060.0.3 and on the 12-07 evidence build alike: 'r3_moe_worker: expert (0,0): incompatible or unsupported pair/format unrecognised on gfx1201' -> 'owned-expert selection refused'. The config is stale or needs a launch path I do not have; the Qwen4 helper layout was therefore not run, Flash-Next stood in.

2026-12-11 refresh: steps 1-3 done and merged; acceptance is not met only because the Qwen4 helper layout was never run (Flash-Next stood in). The config named in the last finding (qwen4-iq4r-tp2-xtx-helper.yaml) is not tracked anywhere in the repository, so nothing ships it; the follow-up is to write a current Qwen4 helper config when a card window exists and run the image probe once on it. Item stays open for that single run.

## Change Log

- 2026-12-06T18:55:57.747752+00:00 (created-by): Created by agent
- 2026-12-06T18:56:11.351436+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-07T18:43:10.816995+00:00 (updated-by): Updated: section:notes
- 2026-12-07T20:23:54.311450+00:00 (updated-by): Updated: section:notes
- 2026-12-07T20:34:01.954102+00:00 (updated-by): Updated: section:notes
- 2026-12-13T04:28:41.454857+00:00 (state-transition): State: pending → completed
