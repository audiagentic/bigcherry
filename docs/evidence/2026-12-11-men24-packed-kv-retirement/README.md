# MEN24: packed KV formats fp8_v4, k6_v4, bf16_fp8 have no shipped consumer (2026-12-11)

Owner direction (2026-11-30, ENG04): refuse the legacy packed caches once no supported consumer exists. This is that check, card-free.

## Reachability

- Shipped configs (`engines/radiance/configs/*.yaml`, 25): `kv-cache-dtype` is `bf16_i8` (9), `fp8` (11), `i8` (3) or `bf16` (1). None names `fp8_v4`, `k6_v4` or `bf16_fp8`.
- libr3d-bc graph bands (`shipped_graph_selections.json`, 14 configs) and helper selections: no band or helper reaches a `fp8v4`, `k6v4` or `b16f8` row (D3-0, docs/evidence/2026-12-11-rum32-d3-0-coverage).
- experiments/, tools/lab, docs/planning/active: the packed names appear only in retirement notes and the patch files that implement the formats.
- bc-serve admitted them through `engine.kv_cache_dtype`'s enum only; `i6r` and `i4r` were already out of it.

## Change

- bc-serve refuses the three formats (`serving.cpp` enum; `serving_test.cpp` plan-key probe uses `bf16`).
- libr3d-bc drops the twelve gfx1100 rows of those caches: gqa6 prefill `b16f8`, `fp8v4`, `fp8v4_{qk8,pv8,qk8pv8}`, `k6v4`, `k6v4_{qk8,pv8,qk8pv8}` and decode `b16f8`, `fp8v4`, `k6v4`,
  with their constraint tables, the three chain entries, the libr4d descriptor fixtures, the answer fixture and the test row lists.
- Unchanged on purpose: the radiance core still parses the names (`core/config.cpp`) and patches rad0051-rad0054 still implement them for libr4d; their kernels stay in
  `units/attn.hip` because the rows that remain share the unit (removing a kernel is the unit's rewrite, RUM42). Refusing the formats in the core is an upstream proposal (RUM21).

## Restore point

Everything deleted is in `b19ca67a2` (origin/main before this change): `git show b19ca67a2:engines/radiance/components/libr3d-bc/attn_decode_rows.cpp` and `attn_prefill_rows.cpp`.
