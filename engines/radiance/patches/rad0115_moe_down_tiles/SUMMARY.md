# rad0115_moe_down_tiles

**Status:** validated
**Plan item:** none

## Summary

Split the MoE down projection into column tiles from 200 and 480 routed rows, as 2.9.0 did (2.11.0: 24 and 120).

## Outcome

Qwen4 steps with the tile thresholds took 11.36 and 11.29 ms against 11.51 and 11.45 ms without them. See the single interleaved runs in the [promotion record](evidence/promotion.json). Both libr3d-bc and libr4d-bc compile the change. The measured gain covers the XTX only.

## Detail

- Check the launch choice again on the next upstream pin.
