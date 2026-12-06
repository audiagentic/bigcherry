# Radiance libr3d against libr3 on the production 27B IQ8R weights (RUM32)

One RX 7900 XTX, Radiance 2.5.0, `rad-kbench -m <qwen3.8-27b-iq8r container> --op gemm_nt_q --kv-cache-dtype i8 --num-speculative-tokens 0 --bench`,
cold weights (256 MiB rotation), 2 cases per geometry, real weight bytes. Arms differ only in `--kernels`: `libr3:libref` against `libr3d:libref`.
Both arms agree with the reference on this container (168 and 156 cases, 0 failures). Device microseconds per call.

## Result

| Token rows | geometries | libr3 total | libr3d total |
|---|---|---|---|
| 1 | 6 | 556 us | 550 us |
| 2-16 | 24 | 2253 us | 2277 us |
| 17 and up | 24 | 10294 us | 8252 us (-19.8%) |

Geometric mean libr3d/libr3 over the 54 geometries both arms ran: 0.930. libr3d is faster by more than 3% in 18, libr3 in 15.

## Why (GPT source review, verified against the source; contributions not separated)

- libr3d prefill stages both operands through LDS and keeps the accumulator in the native layout through the scale fold; libr3 converts the weight fragment per K16 step.
- libr3d skips unused WMMA fragments and their scale folds in the ragged last token tile, which is where M = 65..258 gains most (34-41%).
- libr3d narrow rows choose a dot4 GEMV (M <= 8) or native WMMA; libr3 keeps one narrow WMMA call that still converts per instruction at M 49-64 and N >= 8192.
- libr3 wins where its K-parallel narrow kernel (four waves over interleaved scale groups) has more parallelism: small N or long K, M 17-64 (19-62%), and 5-11% at M = 8 on large N.
- Stored weight bytes are identical (i8a8h, fwht128, group 256, r4d.i8h.w.frag64, r4d.iq8r.s.t16). The sum order of the scaled groups differs, so output bits are not guaranteed equal.

## Decision input

Adopt libr3d for the IQ8R prefill and large-N rows after the same comparison at the production per-rank widths. Keep libr3 K-parallel behaviour only as a narrow override row if it can be built without copying upstream bodies; its advantage comes from edits in the middle of the upstream body, so it needs either an upstream-body hook (a patch) or a kernel of our own.
Not measured here: attention, GDN, logits, MoE and the MXFP4 drafter kernels (rad-kbench cannot reach MXFP4 rows now that Radiance refuses MXFP4 for main weights).

## Geometries (libr3 us, libr3d us)

| geometry | libr3 | libr3d |
|---|---|---|
| N=1024 K=5120 group=256 dtype=i8a8h M=1 | 9.2 | 9.2 |
| N=1024 K=5120 group=256 dtype=i8a8h M=2 | 9.2 | 9.3 |
| N=1024 K=5120 group=256 dtype=i8a8h M=4 | 9.2 | 9.5 |
| N=1024 K=5120 group=256 dtype=i8a8h M=8 | 9.3 | 10.7 |
| N=1024 K=5120 group=256 dtype=i8a8h M=16 | 9.5 | 11.2 |
| N=1024 K=5120 group=256 dtype=i8a8h M=17 | 11.6 | 30.7 |
| N=1024 K=5120 group=256 dtype=i8a8h M=64 | 33.7 | 63.1 |
| N=1024 K=5120 group=256 dtype=i8a8h M=65 | 129.6 | 33.5 |
| N=1024 K=5120 group=256 dtype=i8a8h M=512 | 134.0 | 93.7 |
| N=5120 K=6144 group=256 dtype=i8a8h M=1 | 53.3 | 50.3 |
| N=5120 K=6144 group=256 dtype=i8a8h M=2 | 53.1 | 50.7 |
| N=5120 K=6144 group=256 dtype=i8a8h M=4 | 53.2 | 52.3 |
| N=5120 K=6144 group=256 dtype=i8a8h M=8 | 53.1 | 55.4 |
| N=5120 K=6144 group=256 dtype=i8a8h M=16 | 53.0 | 56.5 |
| N=5120 K=6144 group=256 dtype=i8a8h M=17 | 60.8 | 75.5 |
| N=5120 K=6144 group=256 dtype=i8a8h M=64 | 109.9 | 153.9 |
| N=5120 K=6144 group=256 dtype=i8a8h M=65 | 166.8 | 90.9 |
| N=5120 K=6144 group=256 dtype=i8a8h M=512 | 448.7 | 379.3 |
| N=5120 K=17408 group=256 dtype=i8a8h M=1 | 111.1 | 107.1 |
| N=5120 K=17408 group=256 dtype=i8a8h M=2 | 109.6 | 106.8 |
| N=5120 K=17408 group=256 dtype=i8a8h M=4 | 109.7 | 106.8 |
| N=5120 K=17408 group=256 dtype=i8a8h M=8 | 110.0 | 107.2 |
| N=5120 K=17408 group=256 dtype=i8a8h M=16 | 110.0 | 108.0 |
| N=5120 K=17408 group=256 dtype=i8a8h M=17 | 123.6 | 184.4 |
| N=5120 K=17408 group=256 dtype=i8a8h M=64 | 290.9 | 432.0 |
| N=5120 K=17408 group=256 dtype=i8a8h M=65 | 453.3 | 225.5 |
| N=5120 K=17408 group=256 dtype=i8a8h M=512 | 1278.6 | 1098.7 |
| N=12288 K=5120 group=256 dtype=i8a8h M=1 | 77.5 | 76.7 |
| N=12288 K=5120 group=256 dtype=i8a8h M=2 | 78.1 | 77.0 |
| N=12288 K=5120 group=256 dtype=i8a8h M=4 | 78.7 | 78.9 |
| N=12288 K=5120 group=256 dtype=i8a8h M=8 | 79.8 | 89.6 |
| N=12288 K=5120 group=256 dtype=i8a8h M=16 | 81.1 | 78.9 |
| N=12288 K=5120 group=256 dtype=i8a8h M=17 | 82.1 | 81.8 |
| N=12288 K=5120 group=256 dtype=i8a8h M=64 | 284.2 | 146.0 |
| N=12288 K=5120 group=256 dtype=i8a8h M=65 | 202.5 | 118.6 |
| N=12288 K=5120 group=256 dtype=i8a8h M=512 | 749.2 | 670.5 |
| N=16384 K=5120 group=256 dtype=i8a8h M=1 | 100.7 | 100.5 |
| N=16384 K=5120 group=256 dtype=i8a8h M=2 | 101.0 | 100.9 |
| N=16384 K=5120 group=256 dtype=i8a8h M=4 | 101.8 | 103.2 |
| N=16384 K=5120 group=256 dtype=i8a8h M=8 | 103.2 | 110.1 |
| N=16384 K=5120 group=256 dtype=i8a8h M=16 | 105.3 | 103.9 |
| N=16384 K=5120 group=256 dtype=i8a8h M=17 | 106.7 | 113.6 |
| N=16384 K=5120 group=256 dtype=i8a8h M=64 | 524.4 | 249.0 |
| N=16384 K=5120 group=256 dtype=i8a8h M=65 | 272.3 | 163.4 |
| N=16384 K=5120 group=256 dtype=i8a8h M=512 | 1024.3 | 928.5 |
| N=34816 K=5120 group=256 dtype=i8a8h M=1 | 203.7 | 206.2 |
| N=34816 K=5120 group=256 dtype=i8a8h M=2 | 204.9 | 207.5 |
| N=34816 K=5120 group=256 dtype=i8a8h M=4 | 206.2 | 211.5 |
| N=34816 K=5120 group=256 dtype=i8a8h M=8 | 209.2 | 220.5 |
| N=34816 K=5120 group=256 dtype=i8a8h M=16 | 214.9 | 210.9 |
| N=34816 K=5120 group=256 dtype=i8a8h M=17 | 216.6 | 218.0 |
| N=34816 K=5120 group=256 dtype=i8a8h M=64 | 857.7 | 410.7 |
| N=34816 K=5120 group=256 dtype=i8a8h M=65 | 574.5 | 341.6 |
| N=34816 K=5120 group=256 dtype=i8a8h M=512 | 2158.1 | 1948.7 |
