# libr3 retirement into libr3d-bc: card-free survey of the native blocks (2026-12-07)

Direction (owner, via the lead): libr3 retires into libr3d-bc; the native libraries stay unpatched; our rows sit ahead of
them; upstream source is included, never copied. RCS29's standing rule still applies: a working owned kernel is not
replaced for deduplication; a block moves or goes only where a harness proves identical output or a measurement shows
a gain. Nothing here used a card. Pin 63965a4e (2.6.0), main b447f24d6.

## What this survey can and cannot show

- **Row coverage** is read from the pinned row tables (`libr3d/r3d_rows.cpp`, `r3d_i8_gemm_rows.h`, `libr4d/r4d_rows.cpp`).
- **Kernel-level time ratios** come from the checked-in sweep catalogue (`docs/reference/engines/radiance/kernel-catalog.json`,
  gfx1100: 14 selected libr3 rows over three model containers). It does not cover Flash-Next, Qwen4 or the DFlash drafters
  (its own `gaps` list), and holds bf16 KV cells only.
- **Identical output hashes** (the proof class (a) needs) cannot come from a card-free survey. Every (a) below is therefore
  a *candidate*, with the check that would settle it. The catalogue gives no (a) a pass today.
- Slice 1 of the libr3d handoff (`docs/evidence/2026-12-07-libr3d-handoff-slice1`) already moved six bf16 rows to libr3d
  and **dropped** it: output hashes changed on 3 of 4 prompts, Flash-Next decode fell about 7.5 %, and listing libr3d
  ahead of `libr3_generic` takes 40 to 49 bands from generic (a wrong-output stretch up to KLD 14.9 that disappears when libr3d
  is listed after generic). That result is why every row below is judged against its engine-level behaviour, not the kernel
  ratio alone.

## What production reaches (gfx1100 serving configs)

`engines/radiance/configs` kernel lists and their containers: IQ8R, IQ6R and IQ4R-V4 27B trunks (bf16_i8, i8 or fp8 KV),
Flash-Next `hcbf16` (w4nl64 experts with E4M3 activation, i8 trunk), Qwen4 IQ4R. No config names an MXFP4 dense container
(the MXFP4 27B container exists in the model store and is referenced by no config), no DeepSeek-V4.1 container, no LTX/video container.

## Classification of the 17 `native/*.rw` files

Order is hot-path value. (a) = native row for the same shape, delete block; (b) = owned row in libr3d-bc;
(c) = no production config reaches it.

| # | block | unit | class | basis |
|---|---|---|---|---|
| 1 | `r4d_moe` | MoE grouped GEMM, `w4nl64a8h` | **(b)** | Flash-Next serves w4nl64 experts with E4M3 activation. libr3d's MoE rows are `w4nl64a8i8h/w4nl32a8i8h` (int8 activation), `i8a8`, `mxfp4a8`, `iqr`: no row for `w4nl64a8h`, so there is no native shape to compare. Native form is off for int8 activation in the block itself (`!I8`). |
| 2 | `r4d_gemm_i8a8` | narrow 8-bit GEMM (`Full` follows N and K only) | **(b)**, partly (a)-candidate | libr3d has `gemm_nt_q_i8a8_halo_m16` (group 128, M ≤ 64) and the IQ8R pair. Catalogue: `gemm_iq8r_nt_m16` vs libr3d x0.91 to 1.01 at M=1, "none" at M 2-64 (libr3d row absent in those bands); the block's gain is the ragged 17-31 token band (100 us against 83 us at M 32), which has no libr3d row. Settle (a) at M=1 only with replay hashes; the 2-64 bands stay ours. |
| 3 | `r4d_gemm_8a8_prefill` and `r4d_dt16` (two files) | 8-bit prefill tile incl. IQ8R twins | **(b)** | Hottest cells in the sweep (`gemm_iq8r_tiled`, 19.8 ms, no alternative). libr3d-bc already carries the M ≥ 65 IQ8R tiled row as an include of upstream's unit; the libr3 native form covers `gemm_i8a8_tiled` and the rb8/rb32 twins that are not in libr3d-bc. Becomes owned rows with constraints taken from the row table, like `hc_read_e4m3_bc`. |
| 4-6 | `r4d_gemm_mxfp4a8_{decode,gemv,tiled}` | MXFP4 dense GEMM | **(b)**, correction | Corrected by [the reach table](../2026-12-07-rcs29-config-reach/README.md): the `q6` and `q4bc` 27B containers carry an MXFP4 DFlash drafter, so the rows are reachable where the drafter runs on a gfx1100 rank. libr3d has `gemm_nt_q_mxfp4a8_m16/_tiled`, an (a)-candidate for M ≤ 16 and tiled bands once replay hashes exist. Not deletable. |
| 7 | `bc_b16_decode_impl.h` | decode attention (fp8/i8 KV h256 gqa6 bs16 f16) | **(b)** | bf16-KV cells have no libr3d decode alternative in the catalogue ("none"); the block's reachable forms are fp8/i8 KV, which the sweep does not cover. The header is a **patch-provided** file (rad0051), not upstream source, so libr3d-bc needs a seam to compile it (see "Blockers"). |
| 8 | `bc_b16_prefill_impl.h` | prefill attention native form (`O_R3NATIVE`) | **(b)** | libr3d has `attn_prefill_h256_gqa6_bf16kv` at x0.83 for 65+ rows, and "none" for 2-64 (catalogue). Faster kernel-level at 65+; slice 1's engine-level result argues against assuming it carries over. Candidate for a measured (a)/(b) split by M band on a card. Same patch-header seam as #7. |
| 9 | `r4d_attn_paged_h256_gqa6` | KV-split launch selector | **(b)** | Same family as 8; coupled to `bc_engine_settings.h` (the `attn_native` serving setting). |
| 10 | `r4d_attn_prefill_h256_gqa6` | native paged prefill | **(b)** | Same as 8 (libr3d `attn_prefill_h256_gqa6_i8` and `_bf16kv` rows exist; i8 and fp8 KV not measured). |
| 11 | `r4d_logits_gemm_i8` | logits Form A, MT2/FKB2 int8/TB0/MH1 | **(a)-candidate** | libr3d has `logits_gemm_i8`; the catalogue has no logits op for gfx1100, so no ratio. Needs one kbench on a card plus replay hashes. |
| 12 | `bc_ar_lifecycle_impl.h`, 13 `bc_ar_rendezvous_impl.h` | all-reduce lifecycle and rendezvous | **(b)** | Patch-provided (rad0017) files; libr3d has its own `ar_*` rows but the collective semantics are owned (RAD50/VTP38). Not an (a) without a collective A/B. |
| 14 | `r4d_ds41_ggml` | DeepSeek-V4.1 prefetch | **(c)** | No DeepSeek container in any config. |
| 15 | `r4d_rows.cpp` | RAD47 priority rule for mxfp4 skinny row | follows 4-6 | Only changes the mxfp4a8 rows; stays with them. |
| 16 | `r4d_selftest.cpp` | selftest case additions | follows the kernels | Test-only; moves or goes with the blocks it exercises. |
| – | `rewrites.txt` | text rules | see below | four rule groups, below. |

`rewrites.txt` (four rule groups): (i) `s_wait_storecnt` to `s_waitcnt_vscnt` for the all-reduce units and the fused fp8 quantiser:
stays while libr3 compiles those units, goes with them; (ii) selftest arch gate: test-only; (iii) the three RAD47 `mxfp4a8` constraint
rewrites: (c) with 4-6; (iv) `libgeneric.so` to `libr3_generic.so` in the selftest: test-only.

Shelved (`native-shelved/`, 6 files: fused_quant_fp8.v1.9.0, gdn_chunk_scan, gemm_fp8a8, gemm_iqr, iqr_embed, logits_vocab): none is
applied (the unit is excluded or the rewrite is for an old pin); by the remove-unneeded-code rule they are **(c)** and can be deleted
(the IQR three belong to `bc-iqr`, whose own sources are the live copies; no patch is lost). Check `git log` of each before deleting.

## Units libr3 compiles that no production config reaches

libr3 compiles 83 upstream units (88 in libr4d's build list, 5 excluded by `exclude.txt`). A config-by-config graph is the only defensible
count, and none is checked in. What this survey can state without it:

- Reached in the swept models (kernel catalogue, gfx1100): 14 selected rows, from about nine units (attention gqa6/gqa8 decode and
  prefill, vit h72, bf16 m16/m64/tiled/bias, i8a8, IQ8R, MoE `i8a8`).
- Reached by Flash-Next, Qwen4 and the drafters but not swept: MoE `w4nl64a8h`, all-reduce units, GDN, hc, quant and norm units.
- Not reached by any config's model format (family-level, see the reach table): the 5 DS41 units (`ds41_{elem,ggml,ggml_mr,sparse,walk}`) and `moe_mxfp4` (no MXFP4 expert container): **6 units**. The MXFP4 dense GEMM units were counted here at first and are withdrawn (MXFP4 drafter). A floor, not the full count.

The full count needs `rad-info`/debug-graph per config (host backend, no card where the container declares: the catalogue lists the
exceptions), joined to the unit of each issued row. That is the next card-free step, about half a day.

## Blockers for moving anything into libr3d-bc

1. Four blocks (#7, 8, 12 and 13: the two attention bodies and the two all-reduce headers) rewrite headers that **our patches** provide (`bc_*_impl.h`, rad0017/rad0051).
   libr3d-bc includes upstream files unchanged; it has no way to include a patch-provided header today. A move needs the include seam
   decided first (compile libr3d-bc against the composed source, or hoist those bodies into owned files that the patches include).
2. Library order: libr3d-bc must stay ahead of libr3d; slice 1 showed libr3d ahead of generic displaces bands, so retiring libr3 must not
   leave libr3d listed before `libr3_generic`.
3. Equivalence proofs need a card (unit_harness replay hashes, kernel selection table), so every (a) and every move waits for a window.

## First safe slice

None is clear without a card or the per-config graph. Proposed, in order: (1) the per-config debug-graph reach table (card-free);
(2) delete the (c) set it confirms: only the six shelved files survive the reach check (done), DS41 needs a compile-proved exclusion of
at least two units; (3) on the next card window, settle (a) for
#11 and the M=1 cells of #2 by replay hashes; (4) move #1 and #3 to libr3d-bc as owned rows.

## Include seam for the four patch-provided headers (options)

Facts: `bc_b16_prefill_impl.h`, `bc_b16_decode_impl.h` (rad0051, edited further by rad0053) and `bc_ar_lifecycle_impl.h`, `bc_ar_rendezvous_impl.h`
(rad0017) are real standalone files next to their patch (`patches/<id>/<name>.h`, bound to `patch.py` by a SHA-256 check) that the patch
*creates* in `libr4d/` of the composed source. Components build against that composed tree (`{engine_source}`, `runtime_bundle.py`), so
`libr4d/bc_*_impl.h` already exists when libr3d-bc configures. What libr3 does on top is rewrite the created file (`native/bc_*.rw`) to add
the gfx11 forms; that rewrite is what blocks "libr3 stops rewriting".

- **Option A (recommended, cheaper): fold the gfx11 text into the owned header.** Put the `.rw` replacement text into each owned header under
  an architecture guard (`__gfx11__`/`R3N` already name the native form), update the patch's digest, and delete the four `.rw` files. libr3d-bc
  then `#include`s `libr4d/bc_*_impl.h` from the composed tree with no rewrite, like it includes `r3dh_gemm_i8a8.hip` today. Cost: four header edits,
  four digest updates, the rad0053 edits re-anchored, then the libr3 build as the compile proof and `r3_selftest` (card) for output. Risk: the
  gfx12 text and the gfx11 text share one file, so a gfx12 regression is possible; the guard is the control, and gfx1201 byte identity is checkable
  card-free by compiling the gfx1201 object before and after and comparing the code object.
- **Option B: a component-owned source directory.** Move the headers out of the patches into e.g. `components/libr3d-bc/src/`, make the patches' unit
  hooks `#include` them and the engine build pass that directory (`-I`). Both libr3 and libr3d-bc include one path; patches shrink to the hook lines.
  Cost: a patch-to-component dependency that the patch system has no concept of today (a patch whose hook needs a component's include path), new
  build plumbing in the engine build, and the patch digest binding goes away. More moving parts for the same end state.

Recommendation: A. It reuses what exists (owned header + digest binding + composed source), adds no build plumbing, and the four `.rw` files go
in the same change as the header edit (no shim, callers migrated together).

## Guard for the band-order caution

`tools/tests/release/test_kernel_list_order.py` (this PR): in every shipped config's `kernels:` list `libr3d-bc` precedes `libr3`, and `libr3d`
is either absent or listed after `libr3_generic` (slice 1 of the libr3d handoff: libr3d ahead of generic displaces 40 to 49 bands and gave a
wrong-output stretch). Today no config lists `libr3d`, so the test pins that state.
