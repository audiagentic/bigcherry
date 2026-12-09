# Radiance 2.8.0 bump: contained proof (2026-12-10)

Old: the lane build of Radiance v2.7.0 (main at #2593). New: this branch's lane build (Radiance v2.8.0,
ac71a053). Same session, `gpu` lease per launch (`bigcherry workload measure`, `--no-record`), stock power profile,
launches interleaved old, new, new, old. Run folders are under `<work-root>` scratch; the numbers are the evidence.

## Build and static

pin-bump orchestrator: compile, lane-build, cpu-smoke pass; component tests 43/43; patch package tests pass.
libr3d-bc: upstream 2.8.0 dropped the r3dh i8 layout unit, so `layout.cpp` includes upstream
`libhalo/halo_fp8_layout.cpp` for the `halo_rad_*_i8_block` hooks the native i8 rows name. The mxfp4a8 A-base offset is
overflow-safe (size_t arithmetic); the pinned rewrite hash is re-pinned.

## Resource records, gfx1100 plugin (old 2.7.0 lane plugin against new)

3228 kernels each side: 0 removed, 2940 unchanged, 37 changed, 251 added. Every change is an SGPR count (mxfp4a8
tiled and part kernels +1 to +4; r4dchain split-KV combine kernels -2 to +6). VGPR, spill, private and LDS records of
every existing kernel are unchanged. Added kernels: 248 gdn recurrent update variants (up to 21 VGPR spills in the new
ANC/NORM/CV variants) and 3 r4dchain all-reduce gather kernels.

## Decode, engine tok/s (two launches per arm, interleaved)

| Config | old | new |
|---|---|---|
| qwen27b-tp3-long-q8, decode-1stream | 194.6, 193.2 | 193.7, 193.5 |
| qwen27b-tp3-long-q8, decode-6stream aggregate | 299.0, 306.0 | 302.2, 301.0 |
| qwen4-tp2-xtx-iq4r (gfx1100), decode-1stream | 228.6, 228.6 | 230.3, 228.7 |

No loss on gfx1100 or on the 27B.

## Per-call canary, one 7900 XTX (rad-kbench --bench, old/new/new/old, <work-root> scratch)

`gdn_recurrent_update`, k128/v128, 48 value heads, the ten recorded cases (bc and generic rows, q_len 1 to 16): all 15
checked cases pass, worst rel_l2 6.0e-05 on both sides; per-call device time old against new -0.6% to +1.6% (31.55 to
31.68, 8.09 to 8.22, 9.21 to 9.20, 12.26 to 12.25, 20.26 to 20.38 us on the bc row). The new spilling variants are not
selected by these cases. The recorded fixture is from the 27B, so it has no HC case: the HC rows are covered end to end
by the Qwen4 decode above (+0.4%), not per call.

## TP3 collective band names

The owned collective rows and band cuts equal libr4d's (the gfx1201 side) on the patched 2.8.0 tree, including the cut
at 8192/8193 elements: `test_collective_rows_in_libr3d_bc` (names, band cuts, three-rank exact rows, tunables) passes
with the checked-in fixture unchanged from 2.7.0.

## Not run

27B KLD against the stored reference, draft acceptance counters per cell, long-session 262K resume, remote-MoE helper
lifecycle on gfx1201. The decode canaries show no signal.

## Experimental patches

rad0055, rad0077, rad0085, rad0086, rad0092, rad0095 and rad0102 are re-anchored to the 2.8.0 file split (rad0077's
freed-history ordering edit is dropped: upstream now answers live pageable ownership first; rad0102 reads
`wtab_acc_.patch.n`). `patch-rebase-check --all`: 45 clean, 0 failed. Their hardware behaviour was not re-measured.
