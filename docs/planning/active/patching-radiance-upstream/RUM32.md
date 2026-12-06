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

- [ ] Coverage at 2.5.0, card-free: for every served config, which row each op resolves to today and whether libr3d has an eligible row (shape, dtype, stored weight layout)
- [ ] Measure on one XTX the ops where both have a row (rad-kbench, same operands): keep ours only where it wins or upstream has none
- [ ] Helper contract: what the MoE helper needs from its kernel library (configurator and down-tile pin exports, replay) and how libr3d provides it, or what stays in our library
- [ ] Prove reuse on one kernel: a variant built in our library from unchanged upstream source, selected and hash-equal to the patched one (had_quant_act_fp8, rad0046)
- [ ] Cut configs over to ours-then-native per card family; retire libr3's rebuilt units and .rw rewrites
- [ ] Move rows patched into libr4d (rad0046, rad0049, rad0051-54) into the override library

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

## Change Log

- 2026-12-06T01:03:40.794258+00:00 (created-by): Created by agent
- 2026-12-06T01:04:06.048548+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-06T01:07:46.159367+00:00 (updated-by): Updated: section:notes
