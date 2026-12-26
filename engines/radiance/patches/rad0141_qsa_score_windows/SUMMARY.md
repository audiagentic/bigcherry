# rad0141_qsa_score_windows

**Status:** untested
**Plan item:** RSC48

## Summary

The sparse-attention score table of Qwen4 and Flash-Next is 256 rows tall instead of a whole step.

## Outcome

Host only. The reference kernels select the same pages, byte for byte, with windows as with one launch over the step. No card run: memory gain, replies and speed are not measured.

## Detail

At 2,048 rows and 1,048,576 tokens the table is 2 GiB a card. With 256 rows (or a full decode step where that is more) it is 256 MiB. A wider step is scored and selected in windows that do not cross sequences: the decode sequences in one launch, every other sequence cut on its own. The window bounds are copied each such step from a pinned table into a transient buffer, `qsa_cu`. A drafter's history pass with several sequences and more rows than the table is not recorded, since its windows follow bounds the recording key does not hold.
