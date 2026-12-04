# rad0097_qwen4_converter_bridge

**Status:** untested
**Plan item:** RSC35

## Summary

Experimental checkpoint architecture alias from qwen4_moe to qwen4exp, requiring the published qwen4_moe_text wrapper. Original metadata remains intact.

## Outcome

Not production-qualified. Full checkpoint declaration, conversion and inference are outstanding. Existing Flash-Next alias and serving-core selection are unchanged.

## Detail

Temporary converter bridge only; exact tensor and tokenizer compatibility must be proven. No GQA8 or NVFP4 cache support is implied. Remove after upstream native support passes the same gates.
