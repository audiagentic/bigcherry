# RUM22: DeepSeek-V4.1 rows on gfx1100 through libr3d-bc (2026-12-11)

Restores the 17 ops the gfx1100 ranks lacked (docs/evidence/2026-12-11-rum22-canary/diagnostic) as three owned groups in
`engines/radiance/components/libr3d-bc`, with no build-time source edit:

| group | libr4d units (included unchanged) | rows from |
|---|---|---|
| element | `r4d_ds41_elem` | `r4d_ds41_elem.inc` |
| sparse attention | `r4d_ds41_sparse` | `r4d_ds41_sparse.inc` |
| native-block GEMM | `r4d_ds41_ggml`, `r4d_ds41_ggml_mr`, `r4d_ggml_wmma`, `r4d_ds41_ggml_layout.cpp` + libquant `lq_ggml_{planes,dequant,tables}.cpp` | `r4d_ds41_ggml.inc` |

- Descriptors are libr4d's text: `ds41_rows.cpp` includes the `.inc` files into its own table (the way `r4d_rows.cpp` does) and the plugin serves a copy of each row named with `_bc` (RUM32: no name collision with libr4d in a mixed-arch world; the loader does not refuse duplicate kernel names). Nothing is copied, so a pin bump changes them with libr4d. `gfx11-not-built.toml` no longer lists these units.
- Units are built through generated wrappers that include `bc_gfx11_compat.h` and then the unit; no `.rw`, no `rewrites.txt` line added.
- **Accepted exception:** `r4d_ds41_ggml` issues `s_prefetch_data`, a gfx12 instruction. The ggml wrappers define
  `__builtin_amdgcn_s_prefetch_data(p, n)` to a no-op before the include (a prefetch is a hint, so results do not change). Exit: guard the call by architecture upstream.
- **Why libr3d-bc carries these:** stock libr3d has no DeepSeek rows (the ops are libr4d's), so there is no native gfx11 provider to defer to; D3's
  "shrink libr3d-bc to necessary overrides" must count these three groups as necessary, not as redundant copies.
- **D2 (libr2 retirement) coupling:** libr2 builds `r4d_ds41_ggml` and `r4d_ggml_wmma` for gfx1030 (the 6900 XT IQ2 helper, `components/libr2/units.txt`).
  D2-3 must move those into libr2d-bc as owned units that include upstream unchanged before libr2 is deleted, or the DeepSeek tail helper loses its IQ2 rows.
- Not yet proven: correctness in the harness (rad-kbench cases against libref, one card window for all groups) and the CI lane time delta (see the PR).
