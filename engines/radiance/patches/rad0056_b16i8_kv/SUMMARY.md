# rad0056_b16i8_kv

**Status:** validated
**Plan item:** RUM07/RUM11/RSC46

Scope: packed bf16_i8 KV (BF16 keys, int8 values) on the ABI44 runtime contract.

## Summary

One package: the runtime option and planning, typed stores and readers, the H256 GQA6/GQA8/GQA12 geometries and the
Qwen3.8 and Qwen4-Exp declarations.

## Outcome

Replaces rad0049 to rad0052 with the same composed source less the E4M3-value paths. The [record](README.md) carries
their measurements over.

## Detail

[Patch implementation](patch.py).

Bundle 2140.7.2 preserves upstream-declared row widths for native INT8 KV groups rather than applying the ordinary packed row size to latent groups. The regression checks the 656-byte latent row (512 code bytes, 16 scale bytes and 128 rotary bytes). The [Hy4.1 development evidence](../../../../docs/evidence/2026-12-30-hy41-tp3/README.md) records 146 host KV checks; its GPU measurements used a separate lab build and do not qualify this bundle.

## RSC46 packed page-four attention

Probe and declaration share the H256 geometry check. The R9700 uses the
existing GQA8 page-four unit for causal prefill with dynamic splits, decode
and gated decode with rotation. Decode accepts up to eight query positions
because the unit supports 64 query rows. The existing paired INT8 path
requires INT8 keys and does not apply to this layout.

Drafters over a packed trunk use their own INT8 cache unless they request
native E4M3. The shared choice removes the private Glimmer context copy.
The graph tests cover both choices. This change leaves config defaults alone.
