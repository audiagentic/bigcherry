# rad0056_b16i8_kv

**Status:** validated
**Plan item:** RUM07/RUM11

Scope: packed bf16_i8 KV (BF16 keys, int8 values) on the ABI44 runtime contract.

## Summary

One package: the runtime option and planning, typed stores and readers, the H256 GQA6/GQA12 geometries and the
Qwen3.8 and Qwen4-Exp declarations.

## Outcome

Replaces rad0049 to rad0052 with the same composed source less the E4M3-value paths. The [record](README.md) carries
their measurements over.

## Detail

[Patch implementation](patch.py).
