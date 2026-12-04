# rad0097_qwen4_converter_bridge

**Status:** untested
**Plan item:** RSC35

## Summary

Temporary Qwen4-35B support from zihaomu/radiance fork commit abfa948e122ba231b55059159cbeeb9f1b14fad2, seven commits above the exact Radiance 2.4.1 pin fe12b49a610b6b7f57f747a84369441a258fabe3. Includes checkpoint alias and tokenizer discovery, RDNA4 H256/GQA8/page4 BF16 and INT8 attention, eight kernel rows, upstream regression and calibration sources, and IQR-V4 recipe as reference only.

## Outcome

All twelve owned file edits/additions reproduced byte-identically against the fork and applied idempotently on a prior composed production source. Build, current composed source, actual device issue, pinned checkpoint and reference parity still require qualification. No production promotion yet. Use the separate BC INT8 recipe, not the four-bit fork recipe, by default.

## Detail

See [fork documentation](https://github.com/zihaomu/radiance/blob/abfa948e122ba231b55059159cbeeb9f1b14fad2/docs/QWEN4-35B.md). The fork reports RDNA4 TP1 short-text parity and device tests, not XTX, TP2, long-context or native helper coverage. Preserve exact source provenance; use existing BC patch pipeline and no production pin change. Promote this temporary patch only after normal gates, then retire when upstream provides equivalent qualified support. Reconvert if upstream format or metadata differs. No packed or NVFP4 cache admission expansion.

## Exit and preservation contract

Remove this temporary bridge from active recipes when an upstream release tag contains Qwen4 support. Record the release tag, compare converter metadata and row coverage, reconvert if needed, and repeat the qualification gates before production use. Archive the complete patch directory unchanged under `patches/archive/`; never delete or widen its pinned payload. Preserve the original fork provenance and payload bytes in the archive.

Exact carried files (seven edited, five added). Edited:

- `core/format/checkpoint.cpp`
- `libr4d/CMakeLists.txt`
- `libr4d/r4d_attn_paged_gqa8.hip`
- `libr4d/r4d_plugin.h`
- `libr4d/r4d_rows.cpp`
- `libr4d/r4d_selftest.cpp`
- `tests/checkpoint_test.cpp`

Added:

- `libr4d/r4d_attn_paged_h256_gqa8_bs4.hip`
- `scripts/qwen4_35b_calibrate.py`
- `data/recipes/qwen4-35b-a3b-iqr-v4.recipe`
- `data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe`
- `docs/QWEN4-35B.md`

Exact added kernel rows:

- `attn_prefill_h256_gqa8_bs4_bf16kv`
- `attn_decode_h256_gqa8_bs4_bf16kv`
- `attn_decode_gq_h256_gqa8_bs4_bf16kv`
- `attn_decode_ghq_h256_gqa8_bs4_bf16kv`
- `attn_prefill_h256_gqa8_bs4_i8`
- `attn_decode_h256_gqa8_bs4_i8`
- `attn_decode_gq_h256_gqa8_bs4_i8`
- `attn_decode_ghq_h256_gqa8_bs4_i8`
