# rad0097_qwen4_converter_bridge

**Status:** untested
**Plan item:** RSC35

## Summary

Temporary Qwen4-35B support from zihaomu/radiance fork commit abfa948e122ba231b55059159cbeeb9f1b14fad2, seven commits above the exact Radiance 2.4.1 pin fe12b49a610b6b7f57f747a84369441a258fabe3. Includes checkpoint alias and tokenizer discovery, RDNA4 H256/GQA8/page4 BF16 and INT8 attention, eight kernel rows, upstream regression and calibration sources, and IQR-V4 recipe as reference only.

## Outcome

All twelve owned file edits/additions reproduced byte-identically against the fork and applied idempotently on a prior composed production source. Build, current composed source, actual device issue, pinned checkpoint and reference parity still require qualification. No production promotion yet. Use the separate BC INT8 recipe, not the four-bit fork recipe, by default.

## Detail

See [fork documentation](https://github.com/zihaomu/radiance/blob/abfa948e122ba231b55059159cbeeb9f1b14fad2/docs/QWEN4-35B.md). The fork reports RDNA4 TP1 short-text parity and device tests, not XTX, TP2, long-context or native helper coverage. Preserve exact source provenance; use existing BC patch pipeline and no production pin change. Promote this temporary patch only after normal gates, then retire when upstream provides equivalent qualified support. Reconvert if upstream format or metadata differs. No packed or NVFP4 cache admission expansion.
