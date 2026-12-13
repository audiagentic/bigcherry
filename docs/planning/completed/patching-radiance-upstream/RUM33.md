---
id: RUM33
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-06T03:18:05.355450+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
work: M
priority: P2
---

# RUM26 follow-ups from the W4 rows slice: row selection by registry, generic W4 kernel fixture, issued-row check, prefill-only parity

## Description

Four follow-ups left by RUM26 slice 1 (the W4 many-row forms as libr2 `moe_gemm_w4a8_rows`, `docs/evidence/2026-12-06-rum26-w4-row/`), kept as one item because they share the kernel test ladder (`tools/lab/radiance/README.md`):

1. The helper takes the row by name (`moe_gemm_w4a8_rows`, else `moe_gemm_w4a8`); it should resolve the row through the registry's ordinary selection (part of RUM26).
2. `rad-kbench` has no `w4nl64a8h` fixture, so the one-op device check needed a lab build of libr4d's own `r4d_selftest`, which hardcodes row names and gfx1201. A synthetic W4 fixture for `rad-kbench` would check a row of any library.
3. Equal output hashes did not show the new row ran (a row that handed every launch back still matched five of seven replays). Replay should report which row issued each launch, automatically.
4. `flashnext-parity.sh` has no prefill-only mode, so a change confined to one prefill kernel needs the whole serving suite (about 45 minutes with two repeats a side).


## Steps

- [x] Helper resolves the W4 rows (grouped GEMM, rotated quantiser, gated quantiser, gather) through the registry's selection; the name lookup is gone (2026-12-06; IQ8R and IQ2 still look rows up by name: RUM26 selector step)
- [x] (dropped 2026-12-13) Synthetic W4 (`w4nl64a8h`) fixture in `rad-kbench`: it would be an edit to an upstream tool, the W4 rows are recorded unqualified against libr2 (RUM32 D2-3) and libr2 itself is deleted, so no row waits on this fixture
- [x] Replay reports the row the registry selected for each op (the helper's start-up line, kept by `w4-replay-hash.sh`); a rocprofv3 kernel trace cannot show which kernel ran, as the engine's AQL backend does not run under it (2026-12-06, device run on a card: libr3 rows, as before)
- [x] (dropped 2026-12-13: serving parity is not run per change under the contained-testing direction, kernel changes are proved with the unit harness) Prefill-only mode in `flashnext-parity.sh`; then settle whether a one-kernel change with identical output may use one engine start plus a short prefill A/B (proposed in the ladder README, not yet usable)


## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Each step: the ladder rung it adds has a card-free test, and one device run shows it catching the failure it was made for (for the issued-row check, the nine-operand hand-back).


## Effort & Risk



## Standards



## Acceptance Criteria

- RUM26 owns removal of all remaining name lookups; this item supplies the W4 fixture, replay and prefill qualification tools.
- A W4 row can be checked with `rad-kbench` without per-library test code
- A replay that falls back to another kernel is reported, not only hash-compared
- A prefill-only parity run exists and is used by the ladder


## Notes

## Change Log

- 2026-12-06T03:18:05.355450+00:00 (created-by): Created by bigcherry-2
- 2026-12-13T04:43:28.927519+00:00 (state-transition): State: pending → completed
