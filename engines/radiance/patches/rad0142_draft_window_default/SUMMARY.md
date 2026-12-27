# rad0142_draft_window_default

**Status:** validated
**Plan item:** RSC59

## Summary

A block drafter keeps its own window in the checkpoint slots without a line in the layout.

## Outcome

Two card starts passed: the setting came on by itself with a block drafter and stayed off without one.

## Detail

`--checkpoint-draft-window` is turned on when nothing states it, the drafter is a block drafter with a window of its
own, the model has linear state, and speculation, the prefix cache and checkpoints are on. It is decided before the
first memory probe, since it grows the checkpoint slot. A stated value is left alone; a `false` in the YAML now counts
as stated (it emits no flag, so the loader records it).
