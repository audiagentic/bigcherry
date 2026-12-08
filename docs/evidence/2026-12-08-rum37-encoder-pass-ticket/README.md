# RUM37: an encoder pass needs no remote-MoE admission ticket

Status: card-free test plus the card result below.

Cause: Engine::encode issues the encoder batch without the admission bridge, so no ticket is admitted for it. The rank
thread still handed the rank's Ctx the last parent's ticket (or an empty one), and rad0002's before_pass call in
Ctx::run_step refused it (RAD_E_STATE, "called in the wrong phase"): the engine stopped on the first image.

Change (rad0002, own edits only): Ctx::run_step skips before_pass when b->enc != 0 and the rank thread publishes the
empty ticket for such a batch. Admission coordinator, ledger and the helper plugin are untouched. Token-stream passes,
including multimodal text prefill (enc == 0, n_mm_rows > 0), still need their parent's ticket.

Audit: the vision tower of the three served models (27B, Qwen4, Flash-Next) is the shared VisionTower
(arch/common/rad_block_vit.h): gemm_nt_bias, layernorm, grid_embed, rope, attn_dense, scatter_rows, replicated on every
rank. No MoE, mailbox, collective or remote expert runs in an encoder pass; its scatter_rows into the embedding belongs to
the language pass.

Card-free test: engines/radiance/tests/encoder_pass_ticket_test.cpp, compiled by
test_rad0002_encoder_pass_ticket_matrix_and_mutations against the two PATCHED lines cut from the applied tree and the
generated bridge, with a fake plugin whose before_pass refuses a zero or retired ticket. Cases: encoder + empty ticket runs
(no before_pass); encoder + stale ticket runs without re-arming; encoder while a parent is pending or after retirement
leaves the ledger unchanged; text + empty/stale is refused with nothing run; text + valid runs; multimodal text prefill
still needs admission; an encoder failure propagates; no hand-off unchanged. Three mutations must fail it: bypassing every
pass, bypassing multimodal prefill, handing an encoder pass the parent's ticket.

Exit: RUM42 (engine-declared execution scope, so the bridge need not read b->enc).

## Card result (2026-12-08, one lease per arm, cards gpu0, gpu1 and the R9700 helper)

Layouts: the shipped Flash-Next helper layout (flashnext-tp2xtx-r9700: XTX pair ranks, R9700 head helper; same admission
path and shared VisionTower as Qwen4) and the shipped no-helper Qwen4 layout (qwen4-tp2-xtx-iq4r, the container carries
the tower). The Qwen4 helper layout was not launchable under bc-serve with the lab config (gfx1201 owned-expert refusal at
plan time, on the installed build and on the 12-07 evidence build alike): unrelated to this change.

Control: installed bc-radiance 2060.0.3. Candidate: a local build of this branch (build plan decee5a2f7f5e8c7aa61e87a73248b17,
binary hash 242373a3...), whose patched source differs from the pin tree of the earlier served runs only in core/engine.cpp
(the empty-ticket line) and core/runtime/ctx.cpp (the b->enc guard). Each runtime was started with its own bc-serve and
engine binary; same config, cards and session; fresh engine start per arm; temperature 0.

| arm | requests | result |
|---|---|---|
| control, Flash-Next helper | image first | HTTP 500 "the engine stopped on an error and is not serving (called in the wrong phase)"; engine log "encoder pass failed: called in the wrong phase -- the engine cannot continue" (the failure reproduces) |
| candidate, Flash-Next helper | image, text, image | both images answered "The circle is red and the square is green."; text 200 |
| candidate, Flash-Next helper | text, image, text | image answered after text (stale ticket case); both text rounds identical |
| control, Flash-Next helper | text, text | text 200 |
| control and candidate, Qwen4 no helper | image, text, image | all images answered ("red circle green square"); text hashes equal |

Text: the four prompts (96 max tokens, temperature 0, content and reasoning hashed) give the same combined hash 9ab9dbafbbd42477
on the control and on the candidate, before an image and after one; per-prompt decode time is within 1% (96 tokens 0.918 s control,
0.915 s candidate). Qwen4 no helper: hash d210e446a8a25c0a on both, 0.388 / 0.389 s.

Shutdown: every candidate arm ended with "libr3moe: admission high-water 2, capacity 33, outstanding 0" and "helper 0 stopping
phase=0 transaction=0 placement_fault=0 journal_fault=0"; no error line in the engine log.

Image-probe latency (448 x 448 picture, one request each): Flash-Next helper layout, candidate 0.46 s first, 0.30 and 0.31 s
after; Qwen4 no-helper layout 0.19 / 0.18 s (control 0.19 / 0.18 s, candidate 0.20 / 0.18 s). The tower costs 856.68 MiB a rank
of VRAM on the helper layout ("encoder towers ... vram (default)").

Events of every arm: events/*.json. No KL score was run: the change touches no text path and the text hashes are equal.
