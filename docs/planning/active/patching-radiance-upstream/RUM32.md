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

Breakdown: docs/evidence/2026-12-06-rum32-native-libraries.
- [ ] 1. libr4d-bc: rotated FP8 activation quantiser from unchanged upstream source, selected by library order, output bytes equal to the patched row at model widths (rad0046)
- [ ] 2. libr3d-bc: the same row for gfx11 (native accepts only K = 128)
- [ ] 3. Card-free coverage and weight-layout matrix for native libr3d per served config
- [ ] 4. Qwen dense, quantised GEMM and GDN families on native plus override
- [ ] 5. Native collectives between mixed cards
- [ ] 6. rad0054 FP8 prefill products
- [ ] 7. rad0049 page-4 attention
- [ ] 8. rad0051-rad0053 packed KV families (after a symbol-level reuse check)
- [ ] 9. Helper: several libraries, rows resolved by operation, private exports gone (with RUM26)
      (2026-12-06: the several-libraries half is in: archs.yaml `plugins` lists, the manifest field `helpers[].plugins`, and the helper loads the list in order, the card's own library last. Not yet on a card, and no override library is listed; private exports and the IQ8R/IQ2 name lookups remain)
- [ ] 10. libr2d-bc without source rewrites
      (2026-12-06: libr2d-bc exists with the rotated FP8 activation quantiser row, libr4d-bc's sources built for gfx1030 through libr3's compat header, unit unedited; not yet on a card, not yet listed in a helper's libraries; libr2's own rows still come from rewrite copies)
- [ ] 11. Remove libr3, libr2, rewrite trees and renamed registry wrappers; rename per the naming rule

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Unit harness and rad-kbench per row: output hashes or reference error, time and resource records; debug selection shows the intended library wins; composition check.

## Effort & Risk



## Standards



## Acceptance Criteria

- Native libraries carry no kernel patch and no source rewrite, or each remaining one has a recorded reason and upstream hook proposal.
- Our libraries hold only rows that beat or are absent from upstream.
- No speed or correctness regression on served configurations.

## Notes

The November 2026 non-adoption of libr3d (RCS15-RCS18, RCS23) was measured at Radiance 2.2 and 2.3: its IQR rows were far slower or limited to 3-5 bit and it required scale group 128 against our 256. Those rows stay ours under this design. Re-check everything else at 2.5.0, including collectives, which the 2.2 assessment found missing. libr3d may store weights in different layouts from libr3, so a library swap is not drop-in. Supersedes the order in RUM21 for kernel families.

Naming (owner 2026-12-06): BigCherry kernel libraries take the matching upstream library name with a -bc postfix: libr3d-bc (replaces libr3), libr4d-bc (replaces libbcgfx12 and takes the rows now patched into libr4d), libr2d-bc (replaces libr2; upstream has no gfx10.3 library). Proposed, to confirm: libbciqr's rows fold into libr3d-bc and libr4d-bc; the remote-MoE plugin libr3moe becomes libmoe-bc. Entry points follow upstream r<family>_<op>_<dtype>[_geometry]; rows are named as upstream names them with a _bc postfix so they never collide. Renames migrate every config, component and caller in the same change: no aliases. Radiance's loader strips only the lib prefix and .so suffix, so a hyphenated name is a distinct library (core/plugin/loader.cpp stem_of).


2026-12-06 measurement (docs/evidence/2026-12-06-rum32-libr3d-iq8r): on one XTX with the production 27B IQ8R weights, native libr3d is equal at decode (1-16 rows) and 19.8% faster at 17+ rows; libr3 is faster in 15 of 54 narrow geometries (small N or long K, 19-62%). Plan: list libr3d for IQ8R after per-rank qualification; keep a narrow K-parallel override only through an upstream-body hook (owner: possible patch) or a kernel of our own. Libr3 rewrite classes (136 blocks): 45 MXFP4 (default forms still serve the q4bc drafter), 22 on our own rad0017/rad0051 files (fold in), 19 selftest cases, 50 real kernel edits (moe 23, i8a8 12, switches 7, logits 4, other 4). Deleted: switched-off MXFP4 forms and the unused bc-gfx12 library.

## Change Log

- 2026-12-06T01:03:40.794258+00:00 (created-by): Created by agent
- 2026-12-06T01:04:06.048548+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-06T01:07:46.159367+00:00 (updated-by): Updated: section:notes
- 2026-12-06T01:18:07.598339+00:00 (updated-by): Updated: section:steps
- 2026-12-06T03:23:35.922804+00:00 (updated-by): Updated: section:notes
