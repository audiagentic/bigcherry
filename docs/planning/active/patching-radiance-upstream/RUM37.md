---
id: RUM37
order: 0
plan: patching-radiance-upstream
state: pending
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

- [ ] 1. Card-free: trace the encoder pass in the engine and the helper admission contract; name the missing ticket and who should issue it (engine core or the remote-MoE plugin); decide whether it is a generic core seam proposal or a plugin-side fix.
- [ ] 2. Reproduce on a card: image request as the first request on the Qwen4 helper layout (the image probe tool tools/lab/radiance/image_probe.py, red disc and green square, answer must name both); record the engine's failing step and state.
- [ ] 3. Fix by an extension or plugin if possible, a managed patch only if upstream cannot be changed in time; no flag, no shim.
- [ ] 4. Verify: image probe answers on the helper layout; text-only requests unchanged (text hash, decode, KLD against a stock reference); a vision-capable layout without a helper still answers.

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

## Change Log

- 2026-12-06T18:55:57.747752+00:00 (created-by): Created by agent
- 2026-12-06T18:56:11.351436+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
