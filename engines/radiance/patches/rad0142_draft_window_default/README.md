# rad0142_draft_window_default

## Summary

A block drafter keeps its own window in the checkpoint slots without a line in the layout.

## Outcome

Not promoted. One start on a layout that would change, with its slot size and a prefix hit, comes first.

## Detail

`--checkpoint-draft-window` is turned on when nothing states it, the drafter is a block drafter with a window of its
own, the model has linear state, and speculation, the prefix cache and checkpoints are on. It is decided before the
first memory probe, since it grows the checkpoint slot. A stated value is left alone; a `false` in the YAML now counts
as stated (it emits no flag, so the loader records it).

A hand-started fleet needs a restart to apply a change of this key between left out and `false`: a live reload compares
arguments, cards and plugin options, and the two give the same ones (codex's review of #3802). Managed starts refuse a
reload altogether. Say so when the patch is promoted.
