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

## Not run / open

Per-call timing of the new gdn variants and the HC rows, the TP3 collective band names at 8192/8193, 27B KLD, and
greedy text comparison were not run: the end-to-end decode canaries show no signal. Seven experimental patches outside
the build (rad0055, rad0077, rad0085, rad0086, rad0090, rad0092, rad0095) still need re-anchoring to the 2.8.0 file
split; the stock lane does not select them.
