---
id: KSR05
order: 2
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-22T02:23:36.209259+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P0
---

# Kernel library layout: specialised rows per model, fallback to upstream, less of our own code

## Description

One plan for the kernel libraries, approved by the lead on 2026-12-22 (AEDT). Goal (owner): library layouts that allow highly specialised kernels per model while keeping fallback to common code, with less duplication, less of our own code and upstream used wherever possible.

Replaces KSR01-KSR04, RUM32, RUM55 and RUM42's leftovers (already folded into RUM32), and carries RUM58 as slice 4.

## Steps

- [x] Slice 0: shadow gate. engines/radiance/reference/shadows.toml lists every row of ours that has the same name as an upstream row of its card; the components' built-plugin tests fail on an unlisted or stale entry (PR #3383). No shared row helper until it deletes more than it adds.
- [x] Slice 1 (closed: the copies stay, see Notes): libr4d-bc's owned IQR copies against upstream 2.12's libr4d rows; delete each copy the rules below release. Only the Qwen4 IQ4R configs carry V4 weights, so their shapes decide. First ask what codex-rum64-212's 2.12 runs already compared.
- [ ] Slice 2: libr3d-bc rows shadowing libr3d, MoE and int8 GEMM families (rad-kbench on one card).
- [ ] Slice 3: the other shadows (the collectives moved to KSR13; HC read/write, GDN, gqa8-bs4 attention, prefetch); collectives need two or three cards.
- [x] Slice 4 (from RUM58): the copied all-reduce headers were already gone before this plan reached them (#3244 replaced them with small hooks in upstream's header). On 2.12 upstream wakes the peers of a failed rank itself; the about 30 lines of hooks that overlaps stay (they also fail a refused shared slot at once).
- [x] Slice 4 acceptance (from RUM58): the mixed XTX and R9700 group (qwen27b-tp3-q8) declares and serves on one short start of the 2.12 build. A failed rank waking its peers is covered by the CPU allocation test. Started on the final 2.12 build, 2026-12-22: the mixed group declared and served (receipt libr3d-bc.so, libr4d.so).
- [x] Specialisation (from KSR04) (left this item 2026-12-27, see "What closes"): after the deletion slices, one measured candidate per target model (Qwen4, Qwen3.8 27B, Flash-Next, Muse Glimmer, NemoChonk): replay a recorded same-pin workload, profile the critical path, try an existing upstream fusion first, then an isolated row, then an end-to-end A/B; stop where no repeatable gain shows. A measured win is what brings in a model library.
- [ ] Rows no shipped or candidate config can reach are deleted: derive use card-free if the planner can list rows without a card, else from /graph exports of starts done anyway (Gate E covers four layouts). No starts for coverage.
- [ ] From RUM32: qualify the rows that are built but unselected or delete them (FP8 rotated activation row, Hadamard FP8, IQ8R wide row); route the gfx1201 helper to libr4d-bc; qualify mixed-card all_reduce ranks before replacing old collectives.
- [x] (Left this item 2026-12-27, see "What closes") From RUM32 (upstream seams, ex RUM42): propose the hooks that let libr3d-bc drop rewrite residue: MoE activation allocation extent, attention instantiation option bits, libr4d's untuned defaults in a header (deletes r4d_cfg.cpp), engine-neutral names for the r3_ helpers, the E4M3 W4 MoE form.
- [ ] From RUM55 (patches under libr4d/, libgeneric/, kernelcommon/; baseline 18 at v2.10.1): C1 rad0110, C2 rad0107+rad0108, C3 rad0012, C4 rad0046, C5 collectives rad0032/rad0033/rad0024, C6 the B16 and E4M3 rows of rad0049/0051/0052 and the archive decision on rad0053/rad0054. Each cluster updates recipes, unit-sharing.toml and the catalogue in the same PR; count the patches again at close.

- [ ] Lists per card type in archs.yaml in place of a list in every layout (order step 3 below).
- [ ] Owner 2026-12-23 (the order is replaced by "End state and order" below), rules in docs/reference/engines/radiance/KERNEL_LIBRARIES.md apply to every slice. Order: card split (libr4d-bc gfx1201 only, libr3d-bc gfx1100) -> GLM11 (no shims or facades) -> libr3moe one library per card -> KSR06 boundaries -> the shadow, deletion and patch slices above -> specialisation last.

- [ ] From RCS27 (superseded 2026-12-23): kernel rows of ours that a shipped config selects and that no family in tools/lab/radiance/unit_families.toml checks by name. Owner codex-nck13. Go through them only after the shadow and deletion slices, because a deleted row needs no check. For each: name the existing check that compares it with an independent reference (a selftest case, a built-plugin test, rad-kbench against libref, or a byte comparison in docs/evidence); where there is none, add the smallest one or record that none is possible. Starting groups on the RX 7900 XTX: head-128 and page-4 int8 attention, head-256 and head-128 bf16-KV attention, the window rows, the fused quantisers for group 128 and fp8, GDN conv update, hc read and write, the gfx1100 IQR rows, MoE gather and GEMM, the router, the NemoChonk rows, and the host all-reduce rows (two or three cards). The list comes from names only, so a row may already be covered under its upstream name.

## Detailed Solution & Technical Design

### End state and order (owner, 27 December 2026)

**A library is a card and a job, not a kernel family.** There are three jobs: kernels of one card, exchanges between cards, and the hand-off to helper cards. Each has one source and one built library per card.

| Built library | R9700 | RX 7900 XTX | RX 6900 XT | Holds |
|---|---|---|---|---|
| Exchange (KSR13, new) | libexchange | libexchange_gfx11 | none, helper only | every row that needs two or more ranks; host and peer-to-peer form in one table |
| Own kernels | libr4d-bc | libr3d-bc | libr2d-bc | rows upstream lacks, or a measured win |
| Hand-off (KSR08) | libr3moe | libr3moe_gfx11 | none | mailbox kernels, only loaded in layouts with helpers |
| Experiments | none yet | libr3d-exp | libr2d-exp | never shipped |
| Upstream | libr4d, libgeneric, spechub | libr3d, libgeneric_gfx11, spechub_gfx11 | libr2d, libgeneric_gfx1030 | unpatched where possible; the fallback |

**libr3d-bc is not split into attention, cache, MoE, dense and vision libraries.** Rows that read one weight must agree on its stored form (GLM11, finding 3), and a fused row belongs to two families at once; with separate libraries the list order would decide such cases. The real complaint, one large mixed component, is met in the source: a folder for each family (attention, kv, moe, dense, residual, vision) with its own rows file and its own build unit, linked into the one library. A change to one family then rebuilds only that family. Exchange is different: its rows must match between cards, not within one, so it gets a library.

**Lists are written once per card, not once per layout.** Today 33 layouts spell their list by hand, in eleven versions. archs.yaml already holds the ordered list of a helper card; it gets the list of an engine card as well:

```
engine list of a layout =
    exchange libraries of its cards          if it has two or more ranks
  + engine-plugins of each card type         R9700 first, then XTX (a rank skips libraries without code for its card)
  + hand-off libraries of its cards          if it has helpers
  + libref
```

The layout tool fills in `server.kernels` in the run file when a layout does not state it and prints the list in the start log. A stated list still wins and is for experiments. Expected differences to settle first: Flash-Next names no libgeneric today, and NemoChonk names spechub last where Glimmer names it early. Whether that changes a row is read from the declared graph, card-free; a changed row is kept only if it is no slower.

**Where each item stands, read from main a6980fad1**

| Item | Done | Open |
|---|---|---|
| KSR05 | One card per own library (#3468). Shadow gate (#3383). Slice 1: the IQR copies stay, decided on quality. Unreachable rows removed (#3390, #3547, #3624, #3856). Experiments in their own libraries (KSR11) | 39 rows of ours are still listed beside an upstream row; 12 have a measurement. Eleven of the other 27 are exchange rows (KSR13). 14 patches touch library sources, 18 before |
| KSR06 | Guard (#3486). W4, mailbox and MXFP4 headers in kernel-shared. Model names gone from rows. Diagnostic kernels out of stock builds (#3514) | About 70 listed crossings: most are shim headers (GLM11); the rest are the W4 launch and row contract in libr2d-bc, the helper settings type and its export |
| KSR07 | Pattern document (KERNEL_PATTERNS.md) | No shared parts yet; needs two kernels of our own text |
| KSR08 | Shared headers (#3548), host side in its own library (#3555) | One mailbox library per card; settings type |
| GLM11 | Several units native | Nine shim headers still in use |

**Order across the plans** (owner, 27 December 2026: library work before the speed plans)

| Order | Item | What is left |
|---|---|---|
| 1 | [RSC52](../run-serving-configuration/RSC52.md) | layouts out of the releases |
| 2 | KSR05 | this item: lists per card, shadow rows, family folders |
| 3 | [KSR08](KSR08.md) | PR 4, the settings type |
| 4 | [KSR13](KSR13.md) | the exchange library |
| 5 | [RUM74](../patching-radiance-upstream/RUM74.md) | steps 5 to 7, shorter cache patches |
| 6 | [RUM75](../patching-radiance-upstream/RUM75.md) | two PRs, after KSR08 PR 4 and not beside KSR13 step 2 |
| 7 | [GLM11](../run-glimmer-tp3/GLM11.md) | native code for the units still built through the shim |

The number says who gets a free branch, card or reviewer first. Items that do not wait for each other run side by side. After these seven come the speed plans: RSC48 and RSC56, then NCK23, NCK26, ENG23, GLM16 and RUM77. A speed pull request that is already open is finished; no new one starts before. A measurement that rides on a start needed anyway may still be read.

**Order inside the library work** (owner, 27 December: now, without a stop until it is closed. bigcherry-2 owns all of it, bigcherry-3 reviews its pull requests first.)

1. KSR08, PR 3 and 4. bigcherry-2.
2. KSR13, by codex-rum64-212, now. The two decode groups ([GLM16](../run-glimmer-tp3/GLM16.md) step 3) no longer go before it. Nothing below waits for it. The coded exchange is written as a source file of its own, so that KSR13 moves it unchanged.
3. KSR06, steps 2, 3 and 6. bigcherry-2. Step 3 follows KSR08 PR 4.
4. Lists per card. bigcherry-2, after 1. KSR13 then adds its libraries to one list per card, not to 33 layouts. One PR for the tool with every layout still stating its list and a test that the generated list declares the same graph; one that removes the lists.
5. The 16 shadow rows without a measurement: the case list by bigcherry-2, one session on one XTX by bigcherry-4, then keep or delete by the rules below.
6. Family folders in libr3d-bc: codex-nck13, one PR per family, same units and flags, device code identical. Native units (GLM11) go on beside it.
7. KSR07: look for one part that two kernels of our own text share; move it, or record that none exists.

### What closes, and what cannot yet

| Item | Closes when | Not part of closing |
|---|---|---|
| KSR08 | PR 3 and 4 merged, one start of Flash-Next, Qwen4 and NemoChonk each | |
| KSR13 | Steps 1 to 3 merged and checked | **Step 4, peer-to-peer rows: needs the switch.** They cannot be run here, and a row nothing can reach may not ship (rule 8). The table is built to take them; a new item opens when a host reports peer access. Step 5 is work of GLM16 and RSC56 |
| KSR06 | Every crossing that is not a shim header is gone, or has a written reason | Shim headers: each guard entry names GLM11, which stays open until every unit is native |
| KSR05 | Lists per card, shadow rows settled, library patches each marked keep, move or drop | See below |
| KSR07 | A shared part is in use, or the reason none exists is written down | A streaming policy, until a measurement names one |

Only the peer-to-peer rows and the measurements around them wait for the switch. Everything else can be finished on this host.

Steps that leave KSR05 with this decision, because they are not reorganisation:
- *Specialisation, one candidate per model*: runs in GLM11, GLM16, NCK26 and RSC56, where each gain is measured.
- *Upstream seams*: anything sent upstream needs the owner's approval first; no library waits for it.
- *A named check for every selected row* (from RCS27): stays as a rule for new and changed rows. The rows without a check are listed once, by script, in the closing evidence page.

Close-out: one evidence page with the library table as built, the guard list, the shadow list and the patch list.


Layout: a config's --kernels order is the fallback; no new dispatch. Model library (none until one saves something) -> common library per card family (libr4d-bc, libr3d-bc, libr2d-bc: only what upstream lacks or where we hold a measured win) -> upstream -> libgeneric -> libref. A specialised row is the upstream unit included with template arguments or a define, plus constraints and priority; no copied kernel text.

First model library, when its trigger is met: Muse Glimmer (h128 gqa-8, gqa-16 and window rows) or NemoChonk. Trigger: a second model-specific row set whose constraints or units would otherwise have to live in the common library, or a model row that needs a build definition the common unit must not get.

Rules (lead, 2026-12-22):
- A row of ours enters only if upstream has none for that op and geometry, or a recorded measurement shows ours is faster.
- A row goes when upstream is not slower beyond the measurement's repeat spread. A row measurably slower stays, listed in shadows.toml with the number and its share of a step in the config that uses it; small shares go to the owner, who puts less code first.
- Byte-identical output is not required: within the unit's accuracy bound, plus one KLD run per affected shipped model with no loss against its stored reference.
- Slices are decided against Radiance 2.12, not 2.11.

### Split by card: one override library per card (owner decision, 2026-12-23)

Why: the loader masks a library for a rank as a whole (does it carry code for that card), not row by row. `libr4d-bc` carried gfx1100 and gfx1201 code and is listed first, so a gfx1201-only row in it would also have been taken by the XTX ranks.

Row ownership after the split:

| Library | Card | Rows of this change |
|---|---|---|
| libr4d-bc | gfx1201 only | had_quant_act_fp8_bc; bc_gemm_iqr_nt_m64, bc_gemm_iqr_gated, bc_gemm_iqr_tiled; moe_gemm_w4a8_gemv_bc; gemm_iq8r_nt_m16_bc (new here, was rad0112 lines) |
| libr3d-bc | gfx1100 only | its existing rows, plus the three bc_gemm_iqr_* rows. Its own had_quant_act_fp8_bc replaces the second gfx1100 copy that libr4d-bc had |
| libr4d, libr3d, libgeneric | by card | unchanged fallback |

Where the change goes: the IQR row table, its units and host helpers move to `components/kernel-shared/iqr/` (library rule 6: a library includes nothing from another library's directory); both libraries compile them for their own card (`iqr.cmake`), so there is one source and no copy. `libr4d-bc` compiles upstream's `r4d_gemm_i8a8.hip` from a build-tree copy with two block rules (`native/r4d_gemm_i8a8.hip.rw`); `rad0112` returns to its earlier content. No config changes: every config that loads libr4d-bc without libr3d-bc has only gfx1201 engine ranks, and gfx1100 helper cards take libr3d-bc from archs.yaml.

Selection (existing engine behaviour, not changed):

```
rows(rank, op):
  for library in config.kernels, in order:
    if library has no code object for rank.card: skip all its device rows
    best = highest priority row of library whose constraints hold and whose layout hook accepts the weight
    if best: return best          # a later library cannot outbid it
  return generic or host fallback

gfx1100 rank, IQR weight:  libr4d-bc skipped -> libr3d-bc bc_gemm_iqr_* (before: libr4d-bc's)
gfx1100 rank, IQ8R weight: libr3d-bc gemm_iq8r_nt_m16_bc (IQR rows decline the group/layout)
gfx1201 rank, IQ8R weight: libr4d-bc gemm_iq8r_nt_m16_bc (before: libr4d's gemm_iq8r_nt_m16)
```

Rewrite rule (libr4d-bc, gfx1201):

```
kpar_waves(group 256): token tiles 3 -> 6 waves, 4 -> 5 waves      (were 8, 7)
unroll of the group's two units: 1 if group == 256 and token tiles >= 3, else full
```

Failure behaviour: a rule that no longer matches upstream's text fails the configure step; a row that declines a form falls to the next library. Nothing is off by default: these rows already ship or (IQ8R) replace lines that shipped in rad0112.

The code predates the design-before-code rule; the lead approved the design before the pull request.

### Step 6 first change, dense on gfx1100

Move dense_gdn_rows.cpp, i8a8_rows.cpp and fused_quant_rows.cpp unchanged into libr3d-bc/dense. Include dense/units.cmake in the parent directory scope to own the S09 GEMM, GDN and prefetch units, the fused quantiser and the shared i8a8 generator. Keep keyed cleanup, shared IQ rows, registry, table order and linker inputs in the parent. Leave W4 and expert settings to their owners. No new wrappers or compiler options.

```text
before = build(stock source, pinned inputs)
include(dense/units.cmake)
link(existing target, each dense source in its original position)
after = build(same source with moves, same inputs)
require ordered_rows(before) == ordered_rows(after)
require kernel_code_compare(before, after) reports no changed, added or missing kernels
```

Update source readers, ownership paths and boundary counts together. Stop on a changed instruction, row, source flag or failing component test. Keep subsequent families in separate reviews. No card run for a pure move.

Each family owns a units.cmake included by the parent. Keep the registration and link order in the parent across all moves.

| Folder | Registration sources and build units |
| --- | --- |
| dense | dense_gdn_rows.cpp, i8a8_rows.cpp, fused_quant_rows.cpp. S09 GDN scan and recurrence, GEMM m16, m64 and W2A8, prefetch, fused quantisation and i8a8. Scan and m64 provide callees. The parent retains native/r4d_gemm_i8a8.hip.rw with the rewrite step. |
| attention | attn_prefill_rows.cpp, attn_decode_rows.cpp, attn_h128_gqa8_rows.cpp, attn_h128_gqa16_rows.cpp and packed_rows.cpp. Paged geometries, window, H128 INT8, packed attention and its combined store registrations. |
| kv | kv_store_rows.cpp, model BF16, QK norm and rotary gate, packed QKV store. |
| residual | hc_rows.cpp, hc_shapes.cpp and hc_layout.cpp, HC read and pristine HC units. |
| vision | quant_vit_rows.cpp and the vision quantisation units. |
| moe (last) | moe_bf16_rows.cpp, moe_iqr_rows.cpp, moe_w4i8_rows.cpp, moe_helper_rows.cpp, wfmt_rows.cpp, grouped experts, MoE and IQR wrappers and tile layout. Keep W4 sources and r3_moe_settings.h in place during KSR08. |

KSR13 owns collectives_rows.cpp, ar_tunables.h and the collective units. The parent retains the common registry, layout, shapes, configuration, fusion, shared IQ rows and keyed cleanup.

### Step 6 second change, gated residuals on gfx1100

Move hc_rows.cpp, hc_shapes.cpp and hc_layout.cpp unchanged under residual/. Include residual/units.cmake at the current wrapper definition. It sets absolute paths for the three sources and upstream r3dh_hc_read.hip, and generates units/hc_pristine.hip as before. Keep native/r4d_hc_bf16.hip.rw in the parent rewrite step. Preserve all five positions in the parent link list.

Update the HC checks, standalone scan, boundary keys and built table paths. On identical source and SDK, stop for any difference in compile commands after path normalization, registration order or fields, exports or GPU code. Require the plugin tests without skips. No model start is needed if these match.

## Code Samples & Guidance



## Files

Design that stays in the superseded records, to be read before the slice that uses it: completed/patching-radiance-upstream/RUM55.md (disposition table, cluster order, implementation code M0-M1 and C2-C6a, and the per-cluster gate: unit harness proof, no added spill, private or LDS use, patch archived in the same PR) and completed/patching-radiance-upstream/RUM32.md (the D2/D3 matrix, measured findings and notes, including the zero-graph-band rows already removed). Row inventory: docs/evidence/ksr02-kernel-inventory/.

engines/radiance/components/{libr3d-bc,libr4d-bc,libr2d-bc,libgeneric-gfx11}, engines/radiance/shim and rewrite, engines/radiance/reference/shadows.toml, patches named above, tools/tests/release/test_kernel_shadows.py.

Inventory of 2026-12-22 (480 rows against the installed 2.110.12.0 libraries): 34 libr3d-bc and 5 libr4d-bc rows shadow upstream; libr4d-bc holds about 2,830 lines of owned IQR copies; selection data covered gfx1100 rank 0 only, so "not seen" is not "unused". moe-remote's rows are not covered (RUM26 owns the helper).

## Validation

Per slice: the unit harness or rad-kbench on one card (smallest test that decides), accuracy bound, KLD per affected shipped model; built-plugin tests including the shadow gate; no measurement repeated for a move or a rebuild with the same kernels.

Split by card. Smallest disproving test: declare every shipped model per rank on a card of that rank's type with the old and with the new libraries and compare the kernel chosen for every op and band; the only differences allowed are (a) gfx1100 IQR ops moving from libr4d-bc to libr3d-bc under the same row name and (b) gfx1201 IQ8R gemm_nt_q up to 64 rows moving from libr4d to libr4d-bc. Beside it, card-free: kernel resource records identical for every moved or rebuilt kernel, and the built-plugin tests of both libraries. Stop rule: any other difference in choice or resource record means the split is not merged until explained; if it cannot be removed, the split is dropped and the fix stays in rad0112. No timing run is needed while records and choices are identical.

## Effort & Risk



## Standards



## Acceptance Criteria

Every shadowing row is either deleted or listed with its measurement; the owned IQR copies are deleted or justified row by row; the RUM55 clusters are done or recorded as staying with the reason; the replaced items are closed. No inherited libr3d-bc .rw file remains, or each exception is listed with its reason; no stale libr3 reference remains in lab tools (iq6r_v4_convert_experimental.py, native-mixed-ar).

Every built library carries one card generation; every remaining shim use is listed for GLM11; boundaries as KSR06.

The rows a shipped config selects that have no named check against an independent reference are listed in the closing evidence page (from RCS27).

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



Open (bigcherry-3), 2026-12-23: the scratch attention byte harness (attn_bytes2.cpp) launches 4 of libr4d's 10 packed bf16_i8 rows on gfx1201. The other 6 return rc=-12 for every case, on main as well: attn_prefill/decode_h256_gqa12_b16i8, attn_decode_gq/ghq_h256_gqa12_b16i8 and attn_decode_gq/ghq_h256_gqa6_bs4_b16i8. Three of the gqa12 rows are the ones flashnext-4gpu-bf16i8 selects. Find what those launches need, make the harness pass it, and count a non-zero rc as a failure instead of hashing the empty output. For the fp8 KV retirement (#3477) the compiled kernels were compared instead: no surviving libr4d kernel changed and the 51 remaining h256 gqa12 attention kernels are byte-identical to main; the serving start, KV capacity and a short greedy reply match.

2026-12-23 (AEDT) RCS27 folded in, lead's decision: one step and one acceptance line. What was not taken over, and why, is in RCS27's last note.

## Change Log

- 2026-12-22T02:23:36.209259+00:00 (created-by): Created by agent
- 2026-12-22T14:11:18.093969+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-22T14:27:11.978149+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-22T21:18:16.312387+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:46:59.652064+00:00 (updated-by): Updated: section:steps
- 2026-12-22T23:47:00.639180+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-27T11:05:59.570597+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-27T11:11:33.274057+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-27T12:09:10.325907+00:00 (updated-by): Updated: section:detailed_solution
