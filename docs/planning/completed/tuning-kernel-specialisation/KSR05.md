---
id: KSR05
order: 5
plan: tuning-kernel-specialisation
state: completed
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

### What is left (28 December)

Nothing. The [closing page](../../../evidence/2026-12-28-ksr05-closing/README.md) has the libraries, the reason for each row of ours,
the open connections and the patches. GLM11 deletes the rows judged for upstream, together with its own, so that each layout is
compared once.

### Which kernel stays on the XTX (owner, 28 December)

Upstream's RDNA3 kernels are the default. One of ours stays only where upstream has no version for the shape, or where ours is
faster overall across the sizes our layouts use. The speed of the model must be no worse.

- **Overall** is the total time over the sizes the layouts launch, each counted as often as it is launched. A slower point alone
  no longer keeps a row, and a faster point alone does not either.
- **The model's speed** is checked by a served comparison of the layouts that use the row, prefill and decode, unless the code
  is identical.
- An upstream kernel must also stay within the accuracy bound of the unit, as before.
- A row whose weights are stored in another layout is all or nothing.

The rules of 22 December below hold where they do not disagree. GLM11 has the table and the rows to judge again.

### All steps

Rewritten on 27 December. The finished slices, and the old text of the open ones, are in the file's history.

- [x] **1. Family folders in libr3d-bc.** Dense (#3918), residual (#3921), attention (#3924), KV and vision (#3933), and MoE after the shared helper settings (#3937) each have a build unit in the same plugin.
- [x] **2. One list of libraries for each card type** in `archs.yaml` (28 December). `bc-serve` composes it for a config that states no
  `server.kernels`; `bigcherry.analysis.kernel_lists` (in the Radiance CI build) holds it against every layout's stated list: 21 of 33
  choose the same rows, the 12 that would gain libgeneric fallback rows are named in `kernel_lists_keep.txt`.
- [x] **2b. Remove `server.kernels` from the layouts that compare equal.** Done for the test layouts (#3967). The four production layouts
  that compare equal kept their stated list; the owner then had it removed (28 December, needs 2130.7.0): the row tables of that release
  choose the same rows for all four. `flashnext-4gpu` keeps its list, as the composed one would add fallback rows.
- [x] **3. The 16 shadow rows without a measurement.** Judged by the owner's rule: ten stay with their reason in `shadows.toml` and six go
  to upstream, three of them only if the served Qwen4 comparison in GLM11 is no slower, because the bench cannot replay them.
- [x] **4. Patches on library sources**: one line each on keep, move or drop, with rad0112, 0114, 0115 and 0116 (upstream launch rules, from RUM60). A patch marked drop leaves in the same pull request.
- [x] **5. From KSR06**
  - [x] Move the W4 launch and row contract into kernel-shared (#3943).
  - [x] Retire the private setter and getter. The worker uses the same defaults and older plans can be converted with records-migrate.
- [x] **6. Closing page**: libraries as built, guard list, shadow list, patch list, and the selected rows without a check by name (from RCS27).

From KSR07, a rule and not a step: when two native kernels of our own do the same work, move the common part and prove that no instruction changes.

### Step 4. Library edits on Radiance 2.13

Enumerate the FilePatch paths in the serving-core recipe under kernelcommon, lib*, and spechub. Include the remaining diagnostic edit and the requested AQL edit separately. “Move” gives the destination of the kernel part only. Keep the edit until its replacement passes. The measurements come from existing package READMEs and promotion records. No drop is justified on this pin.

| Patch | Decision | Source and upstream difference | Proof and removal condition |
|---|---|---|---|
| rad0017 | Move with KSR13 | kernelcommon/rad_ar_entry.h and libr4d/r4d_ar_entry.hip, bc_ar_share.h and two-rank exact entry. Upstream rendezvous is local to a DSO. | Keep engine slot ownership. Require mixed-library ranks to join one group and retire it on repeat. |
| rad0021 | Move with KSR13 | libr4d/r4d_ar_twoshot_Nrank_exact.hip and entry declarations. Replaces equal shard allocation with link weights. | 4/4/1 cut recorded 4096-token TTFT from 2516 to 2241 ms. Preserve shard offsets and exact sums on tails. |
| rad0024 | Move with KSR13 | kernelcommon/rad_ar_entry.h. Extends upstream's four-rank switch to three-rank decode. | Compare both sides of ts_min and its zero control. Require all ranks to choose the same protocol. |
| rad0032 | Move with KSR13 | libr4d/r4d_rows.cpp, r4d_args.h, entry and two-shot sources. Adds pieces and duplex partitioning to the whole-message exchange. | Keep the measured tunables and compare exact results with uneven last pieces. |
| rad0033 | Move with KSR13 | Same sources as rad0032. Replaces one reduced store per peer with a shared publication. | Compare once on/off and coded off, flag sequence and repeated generation reuse. Move the five exchange changes together. |
| rad0044 | Keep in diagnostic recipe only | libgeneric/gen_router.hip, gen_plugin.h, gen_shapes.cpp and gen_rows.cpp. Upstream has no matching route replay. | VTP44 materialised-tree comparison and diagnostic compile. Exclude from serving. |
| rad0056 | Keep | `libr4d/bc_b16_{decode,prefill}_impl.h` and bc_kv_rows.h are included by patched upstream libr4d units, which cannot include kernel-shared. Upstream lacks these mixed KV readers. | Keep architecture, runtime, shapes, stores and libref/ref_attn.cpp integration. Require both readers, scale and tail checks, row and device equality before redirecting includes. |
| rad0107 | Keep | libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip. Fused variants use a uniform bound instead of the upstream vector bound. | 1256 to 892 vector spills in the recorded comparison. Recheck those variants on the next pin before removal. |
| rad0112 | Keep | libr4d/r4d_gemm_i8a8.hip. gfx1201 low-tile waves and cached activation loads differ from upstream. | The 27B data includes a chain change. Isolate wave and load rules across gated and plain upstream and owned consumers before removal. |
| rad0114 | Keep in core | core/device/aql.cpp. Upstream orders after any peer work. Both paths here keep that barrier on shared cards. | RUM66 real 11.55 to 11.14 ms per step. Check shared and exclusive cards in both submission paths. This is runtime ordering. |
| rad0115 | Keep | libr4d/r4d_moe.hip. Down G2/G4 thresholds 200/480 instead of 24/120. | Both card libraries use it. The XTX promotion record (rad0115 evidence/promotion.json, ab) reports Qwen4 11.36/11.29 versus 11.51/11.45 ms without it. Require equivalent geometry or matched runs around both switches. |
| rad0116 | Keep | libr4d/r4d_gemm_i8a8.hip. The paired kernel has no chain implementation. Upstream pairs eligible shapes even on chained calls. | Both card libraries use it. The XTX promotion record (rad0116 evidence/promotion.json, ab) reports Qwen4 real 221 versus 211 tok/s. Check chained issue and unchained pairing independently of rad0112. |
| rad0119 | Keep | libgeneric/gen_rows.cpp. The generic library precedes libr3d in the XTX lists, masking the tuned scorer for up to eight heads. Step 2 must preserve selection until the XTX library supplies the row or the generic library follows libr3d. | 120K prompt 5514 versus 4205 tok/s. Require tuned device selection for every affected head count before restoring the generic constraint. |
| rad0126 | Move the XTX dot dispatch with GLM11 | libr4d/r4d_moe_mxfp4.hip. Upstream lacks the local-row dot choice. | Keep expert count and architecture plumbing. Require recorded-route parity and unchanged scalar, pair and wide launch boundaries in the owned unit. |
| rad0127 | Keep | libr4d/r4d_attn_mqa_sparse_h256.hip, r4d_rows.cpp and libref/ref_sdsa.cpp. Upstream lacks the matching sparse mixed-cache reader. | NCK25 checked 145 cases against the rounded control. Require device and reference parity with the same split. |

### Step 5a. Shared W4 launch and host contract

Move the launch header and the contract header and implementation together into kernel-shared/w4. Keep their names, namespace and per-card band decisions. Each plugin includes the shared launch header and compiles the host contract once, in its original link position. The helper settings export stays for a separate review.

```text
for each of gfx1030, gfx1100, gfx1201:
    build base and candidate from the same composed source
    compare HIP commands, exports, all indexed row fields and device code
    run the built plugin checks in both trees
stop on any difference
```

Update the driver, source checks, build inputs and boundary guard. Remove the four W4 cross-library exceptions. Leave HIP source paths unchanged to preserve compilation unit IDs.

### Step 5b. Retire helper-only settings

The sole getter is the XTX grouped W4 launch. Its helper form uses native, fp16 and ahalf set to one and probe zero in every layout. The worker links rad_core, which can export bc_serving_engine_settings, but never installs an engine manifest. Its snapshot then returns those same defaults. Engine processes still use their own public switches. Remove the private setter, getter, configuration loop and probe. Keep provider, ABI and card checks.

```text
load helpers through Registry and verify every requested name and card
read the engine snapshot at the existing XTX launch point
keep mode 0, 1 or 2 + ahalf according to native and fp16
for a stored record, remove only retired leaves and matching provenance
    read the old fields, reseal the converted record and carry the measurement
on strict replay failure without conversion, measure once again
```

Do not change the lookup key. Check migrated and unconverted starts, all public engine forms, the default snapshot with worker linkage, unchanged device code and indexed rows, and the loss of exactly the two helper exports. The retired probe and nondefault helper forms leave the lab manifest too. Update the schema, examples, migration help and library documentation.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

For each family, compare the same composed pin and SDK with equal relative source and build paths. RadAddPlugin.cmake hashes a relative path into -cuid. Compare all HIP commands after replacing only the arm root. Compare all built RadKernelInfo fields by index including optional hook presence, concurrency, chain and collective answers, the exported symbols and kernel_code_compare.py. Require zero changes, additions and removals for a pure move, and both built component suites without skips. Carry source, boundary and registration tests into the family folder. Never start a model on identical code and declarations. Dense #3918 passed with 8,519 functions, 89 rows, 49 HIP commands and 14 exports. The baseline passed all 207 tests and the candidate all 208.

For the per-card library lists prove the resolved order and helper visibility against the current lists before deleting layout keys. Reconcile shadows.toml at each merge. At f92b8fe8c there are 27 unmeasured rows including 11 ar_ rows owned by KSR13. Compare each of the other 16 against the row the real fallback order selects, including libgeneric_gfx11. Do not remove a faster or uniquely accurate row. Preserve the tracked W4 header and row-contract crossings until assigned. For each library patch record the source, upstream equivalent, action and proof. Update KERNEL_LIBRARIES.md, REMOVED_KERNELS.md where a row actually leaves, component README, shadow evidence and the boundary guard.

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
| KSR08 | Shared headers (#3548), host library (#3555), per-card mailbox libraries and shared settings (#3937) | Done |
| GLM11 | Several units native | Nine shim headers still in use |

**Order across the plans** (owner, 27 December 2026: management, deployment and clean-up before speed; the least work first)

| Order | Item | What is left | Effort |
|---:|---|---|---|
| 1 | [KSR08](../../completed/tuning-kernel-specialisation/KSR08.md) | Done. The settings type moved in #3937 | S |
| 2 | [RSC63](../../completed/run-serving-configuration/RSC63.md) | rate of each stage in the start log | S |
| 3 | [RSC59](../../completed/run-serving-configuration/RSC59.md) | two card starts, then promote rad0142 | S |
| 4 | [RSC52](../../completed/run-serving-configuration/RSC52.md) | layouts out of the releases: open pull requests, the new image, the first release | S |
| 5 | [RSC64](../../completed/run-serving-configuration/RSC64.md) | settings page and one table for the owner | S |
| 6 | [RSC55](../../completed/run-serving-configuration/RSC55.md) | lower and warn in place of stopping | S |
| 7 | [RUM75](../../completed/patching-radiance-upstream/RUM75.md) | Done (#3964) | S |
| 8 | [NCK27](../../completed/run-nemochonk-tp3/NCK27.md) | Done (#3963) | M |
| 9 | [RUM70](../../completed/patching-radiance-upstream/RUM70.md) | early warning and the service, GitHub only | M |
| 10 | [RUM74](../../completed/patching-radiance-upstream/RUM74.md) | long anchors, tests, automatic triage of a new upstream release | M |
| 11 | [RSC38](../run-serving-configuration/RSC38.md) | several models behind one port | M |
| 12 | KSR05 | this item | L |
| 13 | [KSR13](../../completed/tuning-kernel-specialisation/KSR13.md) | the exchange library, under way | L |
| 14 | [GLM11](../../active/run-glimmer-tp3/GLM11.md) | units still built through the shim | L |
| 15 | [RUM72](../../active/patching-radiance-upstream/RUM72.md) | container image; needs a machine that can build one | L |

The number says who gets a free branch, card or reviewer first. Items that do not wait for each other run side by side, and work that has begun goes on. Deferred as speed work until these are done: RSC48, RSC56, NCK23, ENG23 and GLM16. No new speed pull request starts before.

**Order inside the library work** (owner, 27 December: now, without a stop until it is closed. bigcherry-2 owns all of it, bigcherry-3 reviews its pull requests first.)

1. KSR08, PR 3 and 4. bigcherry-2.
2. KSR13, by codex-rum64-212, now. The two decode groups ([GLM16](../../completed/run-glimmer-tp3/GLM16.md) step 3) no longer go before it. Nothing below waits for it. The coded exchange is written as a source file of its own, so that KSR13 moves it unchanged.
3. KSR06, steps 2, 3 and 6. bigcherry-2. Step 3 follows KSR08 PR 4.
4. Lists per card. bigcherry-2, after 1. KSR13 then adds its libraries to one list per card, not to 33 layouts. One PR for the tool with every layout still stating its list and a test that the generated list declares the same graph; one that removes the lists.
5. The 16 shadow rows without a measurement: the case list by bigcherry-2, one session on one XTX by bigcherry-4, then keep or delete by the rules below.
6. Family folders in libr3d-bc: codex-nck13, one PR per family except for the paired KV and vision commits, same units and flags, device code identical. Native units (GLM11) go on beside it.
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

2026-12-27, KSR06 and KSR07 merged in; steps reduced to six.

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
- 2026-12-27T13:28:07.831194+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-27T15:51:25.669088+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-27T16:14:50.828347+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-27T17:20:07.758394+00:00 (updated-by): Updated: section:steps
- 2026-12-27T17:25:33.835032+00:00 (updated-by): Updated: section:steps
- 2026-12-27T18:08:27.633100+00:00 (updated-by): Updated: section:steps
- 2026-12-27T18:35:23.039801+00:00 (updated-by): Updated: section:steps
- 2026-12-27T19:08:00.986744+00:00 (updated-by): Updated: section:steps
- 2026-12-28T02:24:27.162612+00:00 (state-transition): State: pending → completed
- 2026-12-29T01:10:43.944835+00:00 (updated-by): Updated: section:detailed_solution
