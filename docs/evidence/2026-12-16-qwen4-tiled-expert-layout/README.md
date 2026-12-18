# Qwen4 IQ8R expert GEMM: the weight stored in 64-row x 128-byte tiles (2026-12-16)

The decode expert GEMM (`moe_gemm_i8a8_bc`) streamed the int8 expert codes at about 250 GB/s. A load-pattern bench with the kernel's own
access pattern (16 passes of 64 rows x 128 bytes, one pass of loads in flight, an LDS store and two barriers; `tools/lab/radiance/expert-stream-bench.hip`,
one 7900 XTX, random cold experts from a 512 MB pool) separated the layout from the kernel. GB/s at 8 / 12 / 16 / 32 experts:

| pattern | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|
| contiguous streaming ceiling | 858 | 946 | 968 | 920 |
| row-major rows (the real layout), one pass in flight | 350 | 310 | 313 | 299 |
| row-major, two passes in flight | 380 | 319 | 319 | 298 |
| row-major, four passes in flight | 367 | 285 | 291 | 311 |
| the same loads, each pass's 64 rows contiguous (tiled) | 905 | 947 | 958 | 937 |
| row-major, 32 columns a block, one / two passes | 346 / 370 | 255 / 282 | 267 / 289 | 284 / 294 |

Prefetch depth and tile width do nothing; the same bytes laid out as 64 x 128 tiles run at the ceiling. The change: libr3d-bc's `moe_gemm_i8a8_bc`
row asks the loader for that layout (`moe_i8_tile.h`, `moe_i8_tile_layout.cpp`: layout, relayout and unrelayout hooks) and the kernel's three
int8 weight loads (the early weight, the main loop, the down body) address the tiles (`native/r4d_moe.hip.rw`). The bytes, their order within a
row, the staging and the arithmetic are unchanged.

## Identity

`rad-kbench -m <qwen4 iq8r df2 container>` with the shipped kernel list, the same 2090.26.0 home with only `libr3d-bc.so` differing (the lane
build's row-major plugin against the tiled one), one full correctness run each side: 20 cases each, 0 differing (verdict and rel_l2 identical per
case). `ab_result.json` holds the per-case timings below.

## Time (`rad-kbench --timing-only`, cold weights, n_expert=256, top_k=8, Zipf routing, ABBA twice, median)

| op | M | row-major us | tiled us | tiled / row-major |
|---|---:|---:|---:|---:|
| gate+up N=1024 K=2048 | 1 | 59.4 | 41.0 | 0.69 |
| gate+up N=1024 K=2048 | 2 | 132.9 | 45.5 | 0.34 |
| gate+up N=1024 K=2048 | 4 | 283.0 | 89.4 | 0.32 |
| gate+up N=1024 K=2048 | 8 | 419.0 | 163.0 | 0.39 |
| gate+up N=1024 K=2048 | 16 | 604.1 | 296.6 | 0.49 |
| gate+up N=1024 K=2048 | 32 | 855.1 | 522.6 | 0.61 |
| gate+up N=1024 K=2048 | 64 | 992.3 | 672.5 | 0.68 |
| gate+up N=1024 K=2048 | 128 | 1024.7 | 704.6 | 0.69 |
| gate+up N=1024 K=2048 | 256 | 1055.4 | 749.0 | 0.71 |
| gate+up N=1024 K=2048 | 512 | 1064.8 | 823.5 | 0.77 |
| down N=2048 K=512 | 1 | 19.3 | 16.1 | 0.83 |
| down N=2048 K=512 | 2 | 39.5 | 27.1 | 0.69 |
| down N=2048 K=512 | 4 | 71.8 | 43.5 | 0.60 |
| down N=2048 K=512 | 8 | 116.6 | 78.5 | 0.67 |
| down N=2048 K=512 | 16 | 227.9 | 156.2 | 0.69 |
| down N=2048 K=512 | 32 | 361.8 | 278.7 | 0.77 |
| down N=2048 K=512 | 64 | 396.6 | 352.6 | 0.89 |
| down N=2048 K=512 | 128 | 417.5 | 371.4 | 0.89 |
| down N=2048 K=512 | 256 | 448.3 | 406.2 | 0.91 |
| down N=2048 K=512 | 512 | 508.6 | 466.7 | 0.92 |

Decode sizes (M 2 to 8): gate+up 2.5 to 3.2x faster, down 1.5 to 1.7x. Prefill sizes (M 128 to 512) are 0.69 to 0.92 of the time.
The kbench routing draw does not say how many unique experts a case touches, so these are time ratios, not bandwidths.

## Resources (full gfx1100 plugin, tiled against the reference built from the same tree)

3566 kernels: 3555 unchanged, 11 changed, none added or removed, all `moe_gemm_q` / `moe_down_dec` (`gemm_unit_resources.txt` is the unit's per
instantiation record). The decode instantiation 158 to 162 VGPRs (160 to 164 with the chain), occupancy 9 both, LDS equal; the row-split instantiations
192/194 to 198/200 (occupancy 8 to 7 on one); prefill instantiations about +4; a few go down (194 to 192, SGPR spills 4 to 0 and 5 to 1).
No scratch or VGPR spill anywhere.

## Not exercised

The engine: decode step time, TTFT and tokens/s at the shipped configuration are measured separately. Load time and VRAM of the converted
weights (same bytes; the conversion is a memcpy permutation on the loader's pool). Flash-Next's W4NL64 expert rows and the 27B GEMMs, which
store rows row-major too and may have the same problem. The tiled form is read by the kernel only through these three loads; the host-side hooks are
checked by the round trip inside the kbench run (the container's planes are converted by `relayout` and the answers match).
