# rad0016_vtp14_rank_code_selection

**Status:** validated
**Plan item:** VTP14

Scope: per-rank kernel code eligibility for a mixed gfx1100+gfx1201 tensor-parallel world. Inert without
`--rank-devices`. The ROCm lane build and the HIP unit tests pass. On cards, per-rank selection works, and the
N3 shared all-reduce rendezvous (rad0017) has landed: mixed-library worlds serve (the 27B on three ranks, the
Qwen4 mixed world's startup report says "the ranks span architectures").

## Summary

Lets each tensor-parallel rank select the kernels its own card runs, so XTX (libr3) and R9700 (libr4d) ranks can share one world when named explicitly with `--rank-devices`.

- Per-library rank code masks (`plugin_rank_mask_` and `row_rank_mask`), with rank-aware `select`, `resolve` and `build_bands`.
- An explicit, ordered rank-to-card list, `--rank-devices`. It permits a cross-family rank set beyond upstream automatic GPU-family selection.
- After declare, every rank gets the reference-kernel gate, a collective-agreement check and a receipt.

## Outcome

Experimental and not promoted. The hang in all-reduce init that a mixed-library world (libr3 + libr4d) had before the
N3 shared rendezvous is gone: with rad0017 the libr3 and libr4d ranks share one all-reduce slot, the engine logs
"all-reduce rendezvous shared by libr4d.so, libr3.so", and a three-rank gfx1100 + gfx1201 world serves. What stops a
model there is its own architecture's divisibility, not this patch (Qwen4's DFlash2 drafter has 16 heads, not a
multiple of three ranks).

## Detail

See README.md and docs/planning/completed/run-dense-27b-virtual-tp/VTP14.md.
