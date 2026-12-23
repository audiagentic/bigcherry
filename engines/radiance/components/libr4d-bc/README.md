# libr4d-bc

## Summary

BigCherry's overlay on upstream `libr4d` for gfx1201, listed ahead of `libr4d` in `--kernels`; Radiance's own library serves every
other row (RUM32). It has two parts: the shared FP8 activation quantiser row, built from upstream source that is included and never copied
or rewritten, and the owned IQR kernels (an overlay that was its own plugin until RUM42 step 7). A row of it wins
where its constraints and the base's weight layout hook accept, and the base library serves everything else.

## Outcome

The IQR rows are the ones the shipped configs serve (qwen 27B and the Flash-Next trunk): the embedding gather, the vocabulary head and the IQR
GEMM family, unchanged by the fold (row names keep their `bc_` prefix). The proof of the fold is the unit harness (`unit_harness.py
overlay-build` and `overlay-measure`, both architectures): output hashes and the kernels' resource records equal to the former plugin's.

The FP8 quantiser row is built, not yet qualified on a card through a live engine: it is not a row a shipped config selects from this library.

gfx1100 gets nothing from this library. A library is masked by card as a whole, so one built for both cards took the other card's rows with it:
the IQR rows for gfx1100 are built by libr3d-bc from the same shared source (`../kernel-shared/iqr`), and libr3d-bc has its own FP8 quantiser row.

## Detail

`had_quant_act_fp8_bc` (`had_quant_act_fp8`) is the rotated FP8 activation quantiser at any multiple of 128. The unit includes
`libr4d/r4d_quant_act_fp8.hip` and calls its file-local launcher with rotation on; the operand shapes are upstream's `libr4d/r4d_shapes.cpp`,
compiled in. Everything but the plugin ABI and what the
IQR overlay exported (`exports.map`) is hidden. Settings and coupling are in [component.toml](component.toml).

`moe_gemm_w4a8_gemv_bc` (`w4_gemv_row.hip`, RUM26 S3c) is the owned W4NL64 Gemv row for gfx1201, listed ahead of `libr4d.so` in `archs.yaml`: inside the card's measured
band of M (`kernel-shared/w4/w4_gemv_bands.h`, derived from the harness tables by `tools/lab/radiance/w4_gemv_bands.py`) it runs the streaming Gemv kernel of
`kernel-shared/w4/moe_w4_gemv_rows.h`, and for every other M, class or operand form it launches libr4d's `moe_gemm_w4a8`, whose unit (`r4d_moe.hip`, from the pinned
source, never copied) and host layout code are compiled in as that base and are not a row of this library. The unit is built for the gfx1201 device pass only: the
gfx1100 pass of this plugin skips it (that card's helper library is libr3d-bc), so no gfx1100 code object holds its kernels. Cost: the .so grows by about 3.2 MB
(3.3 %), the full build time is unchanged within noise.
The row declares no ceiling on M (the remote-MoE helper selects once at its row capacity and launches that row at every row count), so this copy of
the unit also serves the M outside the band; the library exports the unit's form and down-tile pins, and the helper applies them to every library
that has them.

`gemm_iq8r_nt_m16_bc` is libr4d's `gemm_iq8r_nt_m16` over upstream's int8 GEMM unit, built from a copy with the block rules in `native/`: above 32
tokens the K-parallel tile takes fewer waves and rolled group units and no longer spills (docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201).

The IQR rows (`../kernel-shared/iqr/iqr_rows.cpp`, units in `origins.toml`):

- `origins.toml` names each owned unit's upstream path, the commit it was taken from and the last commit integrated;
  `pin-triage` reports a drift of that path as `candidate` (changed upstream) or `blocked` (path or commit missing).
- Rows use libr4d's own layout, relayout and shape host code compiled into this plugin (no lookup in another library; the 8-bit GEMM's split-K helpers are `bc_8a8_host.cpp`, S03b), so the stored
  bytes are unchanged and a layout the base refuses is refused here (the row cannot shadow another weight form).
- A launch the owned kernel declines is handed back to the base's own launch function.
- The owned embedding gather and vocabulary head were removed (KSR05 slice 1): no shipped, candidate or local config has a trellis embedding or head, and
  upstream's `embed_lookup_iqr` (libgeneric) and `logits_gemm_vocab_iqr` (libr4d, libr3d) serve one if it appears.
- The IQR GEMM family (S3c), `bc_iqr_gemm.hip` (+ parts 1 to 3) with rows `bc_gemm_iqr_nt_m64`, `bc_gemm_iqr_gated`,
  `bc_gemm_iqr_tiled`, including the single-band fused prefill tile (the text of the retired patch rad0065). It includes an owned
  extract of the shared 8a8 prefill header, `bc_gemm_8a8_prefill.h` (upstream's text with rad0061's and rad0065's header edits, plus
  libr3's gfx11 blocks; strategy extracted-family in `origins.toml`). Kernel bodies differ per target under `__gfx1100__`, which
  only libr3d-bc builds; the host half, so the two routes only gfx1100 had (the rotated 4-bit table slice route and its scratch rule) are chosen at
  run time from the card. The three host helpers the source asks of upstream's fp8a8 unit (split-K counter, narrow tile geometry)
  are forwarded to the base of the card; a launch without them declines before any GPU work. No hand-back to the base for these rows:
  the source is the base's own code, so a form it declines the base declines too.
