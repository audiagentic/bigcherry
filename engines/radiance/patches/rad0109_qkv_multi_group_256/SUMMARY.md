# rad0109_qkv_multi_group_256

**Status:** untested
**Plan item:** none

Lets the fused q/k/v projection of the attention blocks and the DFlash2 drafter take the activation pair's scale group (128 or 256), so IQ8R layers can use one launch where a row serves it (libr3d-bc's gemm_iq8r_multi_m16_bc). Not run on a card.
