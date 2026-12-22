---
id: KSR05
order: 0
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-22T02:23:36.209259+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Kernel library layout: specialised rows per model, fallback to upstream, less of our own code

## Description

One plan for the kernel libraries, approved by the lead on 2026-12-22 (AEDT). Goal (owner): library layouts that allow highly specialised kernels per model while keeping fallback to common code, with less duplication, less of our own code and upstream used wherever possible.

Replaces KSR01-KSR04, RUM32, RUM55 and RUM42's leftovers (already folded into RUM32), and carries RUM58 as slice 4.

## Steps

- [ ] Slice 0: shadow gate. engines/radiance/reference/shadows.toml lists every row of ours that has the same name as an upstream row of its card; the components' built-plugin tests fail on an unlisted or stale entry (PR #3383). No shared row helper until it deletes more than it adds.
- [ ] Slice 1: libr4d-bc's owned IQR copies against upstream 2.12's libr4d rows; delete each copy the rules below release. Only the Qwen4 IQ4R configs carry V4 weights, so their shapes decide. First ask what codex-rum64-212's 2.12 runs already compared.
- [ ] Slice 2: libr3d-bc rows shadowing libr3d, MoE and int8 GEMM families (rad-kbench on one card).
- [ ] Slice 3: the other shadows (collectives, HC read/write, GDN, gqa8-bs4 attention, prefetch); collectives need two or three cards.
- [x] Slice 4 (from RUM58): the copied all-reduce headers were already gone before this plan reached them (#3244 replaced them with small hooks in upstream's header). On 2.12 upstream wakes the peers of a failed rank itself; the about 30 lines of hooks that overlaps stay (they also fail a refused shared slot at once).
- [x] Slice 4 acceptance (from RUM58): the mixed XTX and R9700 group (qwen27b-tp3-q8) declares and serves on one short start of the 2.12 build. A failed rank waking its peers is covered by the CPU allocation test. Started on the final 2.12 build, 2026-12-22: the mixed group declared and served (receipt libr3d-bc.so, libr4d.so).
- [ ] Specialisation (from KSR04): after the deletion slices, one measured candidate per target model (Qwen4, Qwen3.8 27B, Flash-Next, Muse Glimmer, NemoChonk): replay a recorded same-pin workload, profile the critical path, try an existing upstream fusion first, then an isolated row, then an end-to-end A/B; stop where no repeatable gain shows. A measured win is what brings in a model library.
- [ ] Rows no shipped or candidate config can reach are deleted: derive use card-free if the planner can list rows without a card, else from /graph exports of starts done anyway (Gate E covers four layouts). No starts for coverage.
- [ ] From RUM32: qualify the rows that are built but unselected or delete them (FP8 rotated activation row, Hadamard FP8, IQ8R wide row); route the gfx1201 helper to libr4d-bc; qualify mixed-card all_reduce ranks before replacing old collectives.
- [ ] From RUM32 (upstream seams, ex RUM42): propose the hooks that let libr3d-bc drop rewrite residue: MoE activation allocation extent, attention instantiation option bits, libr4d's untuned defaults in a header (deletes r4d_cfg.cpp), engine-neutral names for the r3_ helpers, the E4M3 W4 MoE form.
- [ ] From RUM55 (patches under libr4d/, libgeneric/, kernelcommon/; baseline 18 at v2.10.1): C1 rad0110, C2 rad0107+rad0108, C3 rad0012, C4 rad0046, C5 collectives rad0032/rad0033/rad0024, C6 the B16 and E4M3 rows of rad0049/0051/0052 and the archive decision on rad0053/rad0054. Each cluster updates recipes, unit-sharing.toml and the catalogue in the same PR; count the patches again at close.

## Detailed Solution & Technical Design

Layout: a config's --kernels order is the fallback; no new dispatch. Model library (none until one saves something) -> common library per card family (libr4d-bc, libr3d-bc, libr2d-bc: only what upstream lacks or where we hold a measured win) -> upstream -> libgeneric -> libref. A specialised row is the upstream unit included with template arguments or a define, plus constraints and priority; no copied kernel text.

First model library, when its trigger is met: Muse Glimmer (h128 gqa-8, gqa-16 and window rows) or NemoChonk. Trigger: a second model-specific row set whose constraints or units would otherwise have to live in the common library, or a model row that needs a build definition the common unit must not get.

Rules (lead, 2026-12-22):
- A row of ours enters only if upstream has none for that op and geometry, or a recorded measurement shows ours is faster.
- A row goes when upstream is not slower beyond the measurement's repeat spread. A row measurably slower stays, listed in shadows.toml with the number and its share of a step in the config that uses it; small shares go to the owner, who puts less code first.
- Byte-identical output is not required: within the unit's accuracy bound, plus one KLD run per affected shipped model with no loss against its stored reference.
- Slices are decided against Radiance 2.12, not 2.11.

## Code Samples & Guidance



## Files

Design that stays in the superseded records, to be read before the slice that uses it: completed/patching-radiance-upstream/RUM55.md (disposition table, cluster order, implementation code M0-M1 and C2-C6a, and the per-cluster gate: unit harness proof, no added spill, private or LDS use, patch archived in the same PR) and completed/patching-radiance-upstream/RUM32.md (the D2/D3 matrix, measured findings and notes, including the zero-graph-band rows already removed). Row inventory: docs/evidence/ksr02-kernel-inventory/.

engines/radiance/components/{libr3d-bc,libr4d-bc,libr2d-bc,libgeneric-gfx11}, engines/radiance/shim and rewrite, engines/radiance/reference/shadows.toml, patches named above, tools/tests/release/test_kernel_shadows.py.

Inventory of 2026-12-22 (480 rows against the installed 2.110.12.0 libraries): 34 libr3d-bc and 5 libr4d-bc rows shadow upstream; libr4d-bc holds about 2,830 lines of owned IQR copies; selection data covered gfx1100 rank 0 only, so "not seen" is not "unused". moe-remote's rows are not covered (RUM26 owns the helper).

## Validation

Per slice: the unit harness or rad-kbench on one card (smallest test that decides), accuracy bound, KLD per affected shipped model; built-plugin tests including the shadow gate; no measurement repeated for a move or a rebuild with the same kernels.

## Effort & Risk



## Standards



## Acceptance Criteria

Every shadowing row is either deleted or listed with its measurement; the owned IQR copies are deleted or justified row by row; the RUM55 clusters are done or recorded as staying with the reason; the replaced items are closed. No inherited libr3d-bc .rw file remains, or each exception is listed with its reason; no stale libr3 reference remains in lab tools (iq6r_v4_convert_experimental.py, native-mixed-ar).

## Notes

### Slice 1 quality check, 2026-12-22: owned IQR set against upstream (copies stay)

Owner's condition: delete only if upstream is no worse beyond repeat spread. Qwen4-35B-A3B IQ4R-V4, 8,240 positions over 4 documents, against the stored IQ8R reference (it gives no absolute IQ4R figure); the arms differ only in the deleted kernels. Our arm repeated byte-identical: that shows determinism, not the noise of a rounding change.

| | R9700 ours -> upstream | 2x XTX ours -> upstream |
|---|---|---|
| mean KL | 0.031346 -> 0.031676 | 0.030458 -> 0.031106 |
| median KL | 0.010547 -> 0.010490 | 0.010661 -> 0.010535 |
| p99 KL | 0.26236 -> 0.25223 | 0.26282 -> 0.27326 |
| p99.9 KL | 1.07186 -> 1.01414 | 0.83709 -> 0.75349 |
| top-1 agreement | 91.517% -> 91.408% | 91.650% -> 91.299% |
| perplexity ratio | 1.0055 -> 1.0119 | 1.0067 -> 1.0089 |

Upstream minus ours, positive = upstream worse. Intervals are 95%. Four documents make the document bootstrap weak; the block figures resample 64 or 256 positions and are not independent documents. Both layouts score the same documents, so they are not independent repeats.

1. KL mean: R9700 +0.00033, documents [-0.00064, +0.00195], blocks [-0.0012, +0.0019] (3 of 4 documents favour upstream). 2x XTX +0.00065, documents [+0.0001, +0.0013], blocks [-0.0002, +0.0016]. NLL mean: R9700 +0.0063 nats, documents [+0.0004, +0.0109], blocks [+0.0013, +0.0112]. 2x XTX +0.0023, documents [+0.0009, +0.0037], blocks [-0.0032, +0.0075].
2. Top-1 discordant positions, ours only / upstream only: R9700 231 / 222, exact two-sided p 0.71; 2x XTX 240 / 211, p 0.19.
3. The 20 largest rises / falls, as shares of the mean difference: KL R9700 +0.00127 / -0.00131 (the other 8,200 give all of it), 2x XTX +0.00104 / -0.00069 (net over half); NLL R9700 +0.0038 / -0.0040 (rest +0.0065), 2x XTX +0.0041 / -0.0034 (rest +0.0016).
4. Kernel level: not measured yet.

Lead's decision: the copies stay; only the R9700 NLL interval excludes zero in every form, so it is not called noise. Next, card-free: read both kernels and name the differing arithmetic; if one is found, measure both against the exact decode in the single-card harness. No more full quality runs.

## Change Log

- 2026-12-22T02:23:36.209259+00:00 (created-by): Created by agent
