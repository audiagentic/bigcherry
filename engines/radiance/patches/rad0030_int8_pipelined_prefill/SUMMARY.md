# rad0030_int8_pipelined_prefill

**Status:** validated
**Plan item:** VTP37

Scope: the fused MLP fold on a trunk whose code pairs have a scale group other than 128 (IQ8R: 256).

## Summary

The fold takes each pair's scale plane at the pair's declared group (RUM06). The VTP37 change this patch was made for,
the pipelined prefill on a rotated-int8 trunk, is upstream's own since radiance 2.11.0 and is no longer carried. One
difference: upstream pipelines such a trunk under `auto` too, where this patch kept it serial unless
`--pipelined-prefill on` was given.

## Outcome

Untested (not promoted). VTP37, w8a8 Qwen3.8-27B on XTX, XTX and R9700 (TP3), 2x ABBA against the build without it:
one-prompt time to first token -17% to -21%, four 4096-token prompts -16%, 4/6/8 streams +7.4% / +7.8% / +8.4%.
A pipelined step is not bit-identical to the serial step at every prompt length (as on an E4M3 trunk): see README.md.

## Detail

See README.md.
