# rad0142_draft_window_default

## Summary

A block drafter keeps its own window in the checkpoint slots without a line in the layout.

## Outcome

Promoted into `serving-core` after two card starts (RSC59 step 5). On `qwen4-tp2-xtx-iq8r-r9700-helper` the window was on by
itself (5.12 MiB of 36.73 MiB a slot) and the second turn hit the prefix cache with no draft refill. No speed was compared.

## Detail

`--checkpoint-draft-window` is turned on when nothing states it, the drafter is a block drafter with a window of its
own, the model has linear state, and speculation, the prefix cache and checkpoints are on. It is decided before the
first memory probe, since it grows the checkpoint slot. A stated value is left alone; a `false` in the YAML now counts
as stated (it emits no flag, so the loader records it).

A hand-started fleet needs a restart to apply a change of this key between left out and `false`: a live reload compares
arguments, cards and plugin options, and the two give the same ones (codex's review of #3802). Managed starts refuse a
reload altogether.

### Promotion record

Tier: profile-evidence

# rad0142_draft_window_default promotion evidence

Model: qwen4-tp2-xtx-iq8r-r9700-helper (the layout leaves checkpoint-draft-window out): one start with a prefix hit.
Model: flashnext-4gpu-bf16i8 (no block drafter window that only this option keeps): one start.
Mechanics: lane build of main 271a2af2c with the experiment rsc59-draft-window; component tests pass. The setting is decided before the first memory probe, and a stated value is left alone.
Activation: qwen4: --checkpoint-draft-window on [auto], the drafter window is 5.12 MiB of 36.73 MiB a slot on rank 0, the second turn had 15296 of 15362 prompt tokens cached with no draft refill. flashnext: off [auto].
Identity: known answers right (1 of 1 long, 1 of 1 short) and no faults on both starts. The patch changes a setting's default; no kernel changes.
A/B: no speed was compared. The hit shows the slot restores, not what a refill would have cost. Every production layout with such a drafter already states the setting, so none changes.
