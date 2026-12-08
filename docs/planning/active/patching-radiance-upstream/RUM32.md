---
id: RUM32
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-06T01:03:40.794258+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Native kernel libraries unpatched, BigCherry kernels in an override library listed ahead

## Description

Owner direction 2026-12-06: keep Radiance's kernel libraries native (libr3d for gfx11, libr4d for gfx12) and put BigCherry's faster or missing kernels in our own library listed ahead of them in --kernels. To change a kernel, include the upstream code and override, or write our own optimised kernel; do not patch or rewrite the native libraries. Upstream rows serve everything we do not beat. Today: libr3 rebuilds libr4d units for gfx11 with text rewrites and libr3d is not used; rad0046, rad0049 and rad0051-54 add rows into libr4d; libbcgfx12 is listed by no config.

## Steps

- [ ] 1. libr4d-bc rotated FP8 row built (#2270): list ahead of libr4d in relevant serving configs; prove selected/issued and byte equality at full model widths.
- [ ] 2b. Retire libr3d-bc's IQ8R wide row once slice 2 (the whole IQ8R `gemm_nt_q`/`moe_gemm_q` family moves to libr3d, one stored form in every band) is decided: needs a gfx1100 engine window; the 2-16 and 17-64 row ratios above 1 must be fixed or accepted with a measured end-to-end no-regression. The row shares libr4d's stored form, so no kernel order is required beside it (docs/evidence/2026-12-08-rcs29-standalone-list).
- [ ] 2. libr3d-bc Hadamard FP8 registered (#2298), IQ8R wide row (#2293): qualify on gfx1100; do not insert its IQ8R ahead of libr3 for 27B without a measured win.
- [ ] 3. Card-free per-config native libr3d rows and layout matrix; confirm actual stored-weight compatibility and output parity before selection.
- [ ] 4. Move dense, quantised GEMM and GDN onto pristine libr3d (shipped by the release since 2050.7.0) plus owned overrides when faster; no duplicate native body. Slice 1 (the six bf16 gemm and attention rows) measured and dropped 2026-12-07 (docs/evidence/2026-12-07-libr3d-handoff-slice1): the rows stay in libr3 and libr3d stays unlisted in serving configs. Reopen only with per-op ordering that leaves libr3_generic bands alone and a Flash-Next and Qwen4 no-regression arm (decode, KLD against a stock reference).
- [ ] 5. Qualify native all_reduce mixed-card ranks; replace old collectives only after exact parity.
- [ ] 6. rad0054 FP8 prefill products as qualified owned rows.
- [ ] 7. rad0049 page-4 attention as qualified owned rows and callbacks.
- [ ] 8. rad0051/52/53 packed KV after symbol reuse and physical-layout check.
- [ ] 9. Helper ordered-library load merged (#2299), W4 selection merged (#2285): add -bc names to archs.yaml, migrate IQ8R/IQ2 name lookups and remove private exports.
- [ ] 10. libr2d-bc row built (#2283): list ahead of libr2 in gfx1030 helper, card parity/selection then retirement of redundant rewrites.
- [ ] 11. Remove active libr3/libr2 .rw trees, renamed registries and consumers once each native or -bc row wins; no aliases or shims; use the naming rule.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Unit harness and rad-kbench per row: output hashes or reference error, time and resource records; debug selection shows the intended library wins; composition check.

## Effort & Risk



## Standards



## Acceptance Criteria

Native kernel libraries remain unchanged; every required owned override is loaded ahead of a matching primary and actually wins at its eligible geometries. Zero active libr3/libr2 .rw files after family-by-family parity, no unselected or unneeded -bc rows in a shipped config, no regression on served cards. Match native/plugin row semantics, outputs, ABI, layout and A/A speed; describe any irreducible core hook and retain fallback until qualification. Selection does not assume a manually set M band.

## Notes

The November 2026 non-adoption of libr3d (RCS15-RCS18, RCS23) was measured at Radiance 2.2 and 2.3: its IQR rows were far slower or limited to 3-5 bit and it required scale group 128 against our 256. Those rows stay ours under this design. Re-check everything else at 2.5.0, including collectives, which the 2.2 assessment found missing. libr3d may store weights in different layouts from libr3, so a library swap is not drop-in. Supersedes the order in RUM21 for kernel families.

Naming (owner 2026-12-06): BigCherry kernel libraries take the matching upstream library name with a -bc postfix: libr3d-bc (replaces libr3), libr4d-bc (replaces libbcgfx12 and takes the rows now patched into libr4d), libr2d-bc (replaces libr2; upstream has no gfx10.3 library). Proposed, to confirm: libbciqr's rows fold into libr3d-bc and libr4d-bc; the remote-MoE plugin libr3moe becomes libmoe-bc. Entry points follow upstream r<family>_<op>_<dtype>[_geometry]; rows are named as upstream names them with a _bc postfix so they never collide. Renames migrate every config, component and caller in the same change: no aliases. Radiance's loader strips only the lib prefix and .so suffix, so a hyphenated name is a distinct library (core/plugin/loader.cpp stem_of).


2026-12-06 measurement (docs/evidence/2026-12-06-rum32-libr3d-iq8r): on one XTX with the production 27B IQ8R weights, native libr3d is equal at decode (1-16 rows) and 19.8% faster at 17+ rows; libr3 is faster in 15 of 54 narrow geometries (small N or long K, 19-62%). Plan: list libr3d for IQ8R after per-rank qualification; keep a narrow K-parallel override only through an upstream-body hook (owner: possible patch) or a kernel of our own. Libr3 rewrite classes (136 blocks): 45 MXFP4 (default forms still serve the q4bc drafter), 22 on our own rad0017/rad0051 files (fold in), 19 selftest cases, 50 real kernel edits (moe 23, i8a8 12, switches 7, logits 4, other 4). Deleted: switched-off MXFP4 forms and the unused bc-gfx12 library.

2026-12-07 slice 1 result (docs/evidence/2026-12-07-libr3d-handoff-slice1): listing libr3d before libr3_generic displaces 40 to 49 generic bands per model; on Qwen4 the output is wrong over a stretch of a long document (KLD up to 14.9, top-1 0.918), on Flash-Next decode is 8% slower, and the six rows served by libr3d are slower still on Flash-Next. With the six rows kept in libr3 and libr3d after the generic library the control is reproduced exactly (Qwen4 KLD 1e-7, top-1 1.0; Flash-Next 112.6 against 112-115 tok/s). The libr3d rows that displace generic bands are not identified and not reported upstream because no serving config lists libr3d.

## Change Log

- 2026-12-06T01:03:40.794258+00:00 (created-by): Created by agent
- 2026-12-06T01:04:06.048548+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-06T01:07:46.159367+00:00 (updated-by): Updated: section:notes
- 2026-12-06T01:18:07.598339+00:00 (updated-by): Updated: section:steps
- 2026-12-06T03:23:35.922804+00:00 (updated-by): Updated: section:notes
- 2026-12-06T13:23:30.219991+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
