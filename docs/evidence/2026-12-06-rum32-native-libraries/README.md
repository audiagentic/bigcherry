# Native kernel libraries with BigCherry override libraries (RUM32): first breakdown

A GPT source review of Radiance 2.5.0 on 2026-12-06, read-only (no build, test or run). **Checked** marks what was
verified against the source afterwards. The coverage is partial: no complete per-config row mapping, weight-layout
comparison or per-rewrite verdict exists yet.

## What native `libr3d` already offers (as reviewed)

- Likely candidates: BF16 GEMMs, group-256 IQ8R activation quantisers, H256/GQA6/page16 attention with BF16 or int8
  KV, GDN scan and recurrence, router and MoE scatter/gather, exact all-reduce for 2, 3, 4 and 8 ranks.
- Stays ours: IQR trunk, embedding and vocabulary; E4M3 and page-4 attention; FP8 prefill products; W4 expert rows;
  IQ2 experts; the remote-MoE mailbox.
- Unresolved: IQ8R trunk and expert GEMM layouts, DFlash2 attention, HyperConn, sampling-side operations.
- `had_quant_act_fp8` on `libr3d` accepts only K = 128 (`r3d_rows.cpp`, `cHadQuantFp8`). **checked**

## Blockers to check before using `libr3d`

- Weight layout and relayout callbacks differ per library; stored weights may not be interchangeable.
- The MoE helper loads one library file, looks rows up by name and calls private exports (configurator and tile pins).
- Mixed-card ranks must interoperate on collectives, and an override library must register rows only for its cards.

## Building variants by including upstream source

- `rad_quant_act_fp8` in `libr4d/r4d_quant_act_fp8.hip` is a file-local function, so a unit in our library that
  includes the file can call it with the rotation flag. **checked** (not yet compiled; including the file also defines
  its exported entry points, so symbol visibility must be confirmed).
- Page-4 attention: the launch templates are reachable by inclusion, but the registration macro is undefined at the end
  of the unit, so our wrappers must be written after the include.
- rad0051 to rad0054 change shared bodies; whether each variant is expressible by inclusion is not established.

## Ordered slices

1. `libr4d-bc` with the rotated FP8 activation quantiser, built from unchanged upstream source; selected through the
   normal library order; output bytes equal to today's patched row at full model widths.
2. The same for `libr3d-bc`.
3. Coverage and weight-layout matrix for native `libr3d`, from the recorded declaration receipts, without a GPU.
4. Qwen dense, quantised GEMM and GDN families on native plus override.
5. Native collectives between mixed cards.
6. rad0054 prefill products. 7. rad0049 page-4 attention. 8. rad0051 to rad0053 packed KV.
9. Helper loads several libraries and resolves rows by operation. 10. `libr2d-bc` without rewrites.
11. Remove `libr3`, `libr2`, the rewrite trees and renamed registry wrappers.
