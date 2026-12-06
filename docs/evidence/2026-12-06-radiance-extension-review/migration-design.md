# First patch moves to Radiance extensions: design notes

A GPT design review of `main` on Radiance 2.5.0, 2026-12-06, read-only (no build, test or run). Points marked
**checked** were verified against the source afterwards; the rest is as reviewed and not yet proven.

## Selection decides whether a move works

- Library order in `--kernels` is absolute: the first library with any matching row supplies the kernel, and a row's
  priority only ranks rows inside one library (`core/plugin/select.cpp`, `docs/PLUGIN.md`). **checked**
- A row moved into one of our libraries is used only if every serving config that needs it lists that library, ahead of
  any library that also matches. **checked**
- `libbcgfx12` is built and shipped but no serving config lists it, so none of its rows is selected today. **checked**
- Some Flash-Next configs list `libr4d` before `libr3moe` and do not list `libr3`. **checked**

## rad0046: rotated FP8 activation quantiser stays, block-FP8 weights go

- `had_quant_act_fp8` is a standard operation; register it in `libr3`, `libr2` and `bc-gfx12`.
- The patch calls a private `rad_quant_act_fp8(a, stream, true)` wrapper that the ABI does not export. Either own an
  equivalent launch or keep that one small edit until upstream exports it.
- Every other edit serves block-FP8 expert weights and is deleted once nothing asks for them.
- The `libbcgfx12` FP8 expert GEMV row serves the same refused format and belongs to that deletion.

## rad0054: FP8 prefill products

- Six kernel-side edits move (11 rows, to `libr3` and `bc-gfx12`); the `prefill_fp8` option, its propagation,
  architecture checks and admission stay as core edits (14), because kernel plugins cannot add engine options.
- The upstream launch templates are internal to the unit that instantiates them: moving needs an owned launch unit or an
  upstream-exported specialisation.

## rad0049: page-4 E4M3 attention

- Eight rows (prefill, decode, gated, rotated gated, for two geometries) can move to `libr3` and `bc-gfx12`; chain
  callbacks must come with them (`libr3` currently returns none for its own rows).
- The architecture capability edits stay. The shared `bc_kv_rows.h` registration stays until rad0051, rad0052 and
  rad0053, which append to it, move too.
- Same launch-template limit as rad0054.

## Order

1. Make the serving configs list the owned libraries where their rows must win, derived rather than hand-kept.
2. `had_quant_act_fp8` rows: the smallest proof that a patched behaviour can move into a library.
3. rad0054 kernel rows, then rad0049, each only once an owned launch unit is shown to reuse the engine's templates
   without copying kernel bodies. Otherwise keep the small launch edit.

## Open risk

Where upstream does not export a launch specialisation, a move either copies kernel code (against the objective of
helpers and rows following the engine) or keeps a patch. Each such case needs an upstream hook proposal.
