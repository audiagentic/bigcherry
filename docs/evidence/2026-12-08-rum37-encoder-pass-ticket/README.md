# RUM37: an encoder pass needs no remote-MoE admission ticket

Status: card-free part. The card sequence (image probe on the Qwen4 helper layout) is recorded here after its window.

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
