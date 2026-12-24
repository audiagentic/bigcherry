# rad0109_qkv_multi_group_256

**Status:** untested
**Plan item:** none

## Summary

Lets the fused q/k/v projection of the attention blocks and the DFlash2 drafter take the activation pair's scale group (128 or 256).

## Outcome

Untested on a card.

## Detail

IQ8R layers can use one launch where a row serves it (the experimental libr3d-exp plugin’s gemm_iq8r_multi_m16_bc).
