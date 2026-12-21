# rad0121_glm04_museglimmer_owned

**Status:** validated
**Plan item:** GLM04

## Summary

The museglimmer plugin honours --tp-ownership, so Muse Glimmer 1.5 IQ8R can split unevenly over three ranks with its two-head KV cache (kv=1,1,1;kvfirst=0,0,1).

## Outcome

Not run on a card yet. The patch applies and the split arithmetic passes card-free tests.

## Detail

- Q, gate and O follow each rank's query range, K and V its KV range, gate_up and down its feed-forward rows; the vocabulary keeps the even split as explicit spans.
- IQ8R scale groups run along each row's input, one scale a row, so a one-head (128-row) K or V shard cuts no group.
- The DFlash2 drafter takes its KV heads from the query split when a target head is copied. Other drafters and non-IQ8R containers are refused under a split.
