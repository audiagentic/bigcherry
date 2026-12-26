---
id: KSR11
order: 0
plan: tuning-kernel-specialisation
state: completed
created-at: '2026-12-23T22:42:42.320513+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Experimental kernel libraries, one per card, and moving every unused kernel out of the shipped ones

## Description

Owner order, 2026-12-24: unproven kernels get their own libraries, one per card type. They are built with the shipped libraries, never released, and listed ahead of them only in test runs. Every kernel we have that is unused or experimental moves there straight away. A kernel is moved, never copied, and leaves on promotion or rejection. Approved for implementation.

This replaces KSR10 (an optional library for the DeepSeek and GGML rows): those rows move to the experimental RX 7900 XTX library instead.

### Inventory

Every row of our three libraries, plus the split-cache rows that patch rad0056 adds to upstream's libr4d ([list](../../../evidence/2026-12-24-kernel-row-inventory/inventory.tsv), [method and limits](../../../evidence/2026-12-24-kernel-row-inventory/README.md)):

| Library | Rows | Stay | Move | Delete |
|---|---|---|---|---|
| libr3d-bc (RX 7900 XTX) | 99 | 80 | 18 | 1 |
| libr4d-bc (R9700) | 6 | 5 | 0 | 1 |
| libr2d-bc (RX 6900 XT) | 10 | 6 | 4 | 0 |
| libr4d, rows of rad0056 (R9700) | 17 | 9 | 3 | 5 |
| Total | 132 | 100 | 25 | 7 |

**Move**

| Rows | To | Why keep them |
|---|---|---|
| 17 DeepSeek and GGML rows | libr3d-exp | Owner keeps this code; no other XTX library has it |
| `gemm_iq8r_multi_m16_bc` | libr3d-exp | Goes with patch rad0109, its only caller; untested |
| 4 rows for NemoChonk's expert format | libr2d-exp | The helper works but was slower (nck22-helper) |
| 3 Qwen4 16/8 attention rows, head 256, 8 queries a key | libr4d-exp | Proven on the card in RSC46; the layout does not switch 16/8 on |

**Delete** (restore point recorded)

| Rows | Why |
|---|---|
| `bc_gemm_iqr_gated` on both cards | No layout uses the operation, and upstream has a row for it on both cards |
| 4 rows of rad0056 for head 256, 6 queries a key, cache pages of 4 | The 27B uses pages of 16 |
| `attn_decode_ghq_h256_gqa12_b16i8` | Flash-Next uses the form without rotation |

**Unused by a shipped layout but staying:** three int8 attention rows that local serving layouts use, rows only the helper processes use, and `ar_twoshot_8rank_exact_host`, which keeps the exchange sizes of the XTX and R9700 ranks equal. `moe_gemm_i8a8_bc` on the RX 6900 XT stays if #3632 adds its Qwen4 helper layout, otherwise it moves.

**Variants inside used rows.** About 6,300 kernels are built for weight formats that no layout has. They are generated from a list, so there is nothing to keep: KSR09 steps 3 and 4 delete them.

**Patches.** rad0127 (NemoChonk 16/8) is an experiment patch and in no shipped build. Its kernels move after NCK25's card test, which is running on them. The other kernel patches outside the shipped set are diagnostics or host tests, not candidates.

**Lab kernels.** 11 programs and one script from the October FP8 residual study (`hc-down-fp8-*`, `hc-pf2-quant-*`, `hc-upmix-*`, `ndump-quant-check`, `hc-wdump-libr4d-patch.py`), `rdna2-draft-bench` and `nck03_dot4` belong to closed work: delete. `nck03_mxfp4` stays until NCK15 closes. The others measure hardware or time shipped rows; they are tools, not candidates.

**Kernels being written now**

| Work | Rule |
|---|---|
| #3645, NemoChonk up kernel (codex-nck13) | Merged into libr3d-bc on 2026-12-24 (c56ccf3e7) |
| Qwen4 16/8 rows for the XTX (branch node/rsc46-xtx) | Merge into libr3d-exp, not libr3d-bc |
| NemoChonk down kernel and later | Start in libr3d-exp |

## Steps

One PR each. Steps 1 to 3 in order; 4 to 7 in any order after 3. Owners, confirmed by the lead on 2026-12-24: codex-nck13 steps 1 and 2, bigcherry-2 steps 3, 4, 5 and 8, others as named. bigcherry-3 reviews.

1. **Build seam and release exclusion.** `experimental` field, separate output home, tests that a release cannot contain it. No library yet; tested with a small fixture component. M.
2. **libr3d-exp** with the 17 DeepSeek and GGML rows and `gemm_iq8r_multi_m16_bc`, its rows file, and the CI stage. KSR10 is closed as superseded in this PR. M.
3. **Test home and row check**: the command that prepares a test run and proves which row it used. S.
4. **libr2d-exp**: the four NemoChonk helper rows. S.
5. [x] **rad0056**: delete its five unused rows. The three Qwen4 16/8 rows stay in the shipped library: the owner released Qwen4 16/8 for general use on 26 December (RSC46), so libr4d-exp is not needed here. S. Done, 26 December: libr4d.so 234,479,472 to 234,312,840 bytes (166,632 less); `kernel_code_compare` 22,166 kernels unchanged, 0 added, 10 removed (the page-4, 6-query ones); no band of the 12 configurations in `graphs.json` was covered by a removed row. The rotated 12-query row's kernels come with the launch function that the non-rotated row also uses, so they stay.
6. **Delete `bc_gemm_iqr_gated`** on both cards, together with KSR09 steps 3 and 4. Owner codex-rum64-212, who owns kernel-shared/iqr.
7. [x] **Lab clean-up**: delete the programs named above and repair links. S. Suitable for a local model. Done: programs deleted in #3660; the one link left to a deleted program repaired afterwards.
8. **Gate**: dropped, 26 December. A list of each row's user, kept by hand, would show that someone wrote a user down, not that a row is used, and it goes stale. The built-library tests already pin the rows of libr3d-bc, libr4d-bc and libr2d-bc, the rad0056 test now pins its rows, and rule 11 of KERNEL_LIBRARIES.md sends unproven rows to the experimental library. A PR that adds a row to a shipped library names its user (rule 8).

9. **Index of removed kernels**, and a step in the new-model guide that reads it first. Owner codex-rum64-212, after #3664; it also owns step 6, the largest single removal. One docs PR, independent of steps 1 to 8. S.

## Detailed Solution & Technical Design

### Libraries

| Library | Card | Listed ahead of |
|---|---|---|
| libr3d-exp | gfx1100 | libr3d-bc |
| libr4d-exp | gfx1201 | libr4d-bc |
| libr2d-exp | gfx1030 | libr2d-bc, in the helper's list |

Each is a normal component beside the others. A library exists only while it has rows. KERNEL_LIBRARIES.md applies in full, with one exception: rows that still compile through the imitation headers may move as they are, with their entries in the boundary test moved one for one. New rows may not use those headers.

Moved, not copied: a file goes to the new directory in the PR that removes it from the old one. Source that both sides need goes to kernel-shared. An experimental library includes nothing from a shipped library's directory, and the reverse.

### Why a release cannot contain them

A release takes every `radiance_home/kernels/*.so`. A library built there would ship. So the output goes to a second home beside it:

```
<build>/radiance_home/kernels/        libr3d-bc.so ...      shipped
<build>/experimental_home/kernels/    libr3d-exp.so ...     never read by packaging
```

Neither the packer nor the C++ installer accepts a path outside `radiance_home`, `bin` and the runtime prefix. The engine identity is a digest of `radiance_home`, so a change to an experiment does not invalidate stored plans.

Three further guards:
- the build fails if an experimental component's output reaches `radiance_home`;
- packing fails on any library whose own plugin name is an experimental component's, whatever its file name;
- a production layout that lists one fails a test (RSC50). Layouts are not in releases (RSC52).

The release record lists the components in the release. Experimental ones are left out, because their files are not there.

### Rows file

Each experimental component has `rows.toml`, so the library cannot turn into an attic:

```
[row.moe_mx_down_shared_bc]
plan = "NCK26"            # open plan item that decides it
replaces = "moe_gemm_mxfp4a8_bc"
reason = "share expert weights across eight inputs"

[row.embed_lookup_ggml_qk32_bc]
plan = "KSR11"
hold = "owner: DeepSeek is deferred, keep the code"
```

A test fails if a built row is not listed, a listed row is not built, or a row's plan item is closed. Rows with `hold` need no open plan item.

### Test run

The engine takes the first library in the list that has a matching row, and does not look at later ones for a better match. The list alone therefore decides. A managed start refuses a home that does not contain its own launcher, so a test run gets a complete home:

- `bin/`: copies of the engine and the launcher;
- `radiance_home/`: links to every file of the build's home, plus the experimental library.

Both arms of a comparison use this same home. Only `kernels` differs: the layout's own list, or the same list with the experimental library in front. Everything else, including the engine identity, is then equal. For a helper card the list is in `archs.yaml`, so the test home gets its own edited copy, one home for each arm.

**One candidate at a time.** An experimental library with several rows could change more than the row under test. The build option `BC_EXP_ROWS` limits which rows it registers. The row check then compares the declared graphs of both arms and refuses the run unless the only differences are bands of the named row.

Traps, each found earlier:
- Rows that read one weight share its stored form. A candidate that needs another form must bring every row that reads that weight.
- A row with loose limits takes sizes it was not meant for, because this library is first. State the limits; the row check shows any extra band.
- An experimental library declares only operations its rows serve. A model may choose another graph when an operation is declared; the row check shows that too.
- Exchange rows must have the same size cuts on every rank. An experimental exchange row needs all cards of the layout.

### Promotion

| Check | Pass |
|---|---|
| Output | Identical bytes. If not: error against the reference library no larger than the row it replaces, then one KL run on each affected model. Mean KL at most 0.003, or for NemoChonk no more than a step size change alone gives (0.004 to 0.005) |
| Registers | No spills to scratch memory |
| Kernel time | Weights cold (not in cache), shapes from a recorded run, two passes. No served shape slower than the repeat spread |
| Engine | Alternating runs at 1, 2, 4 and 8 clients on the shipped layout. No client count slower beyond the repeat spread, and at least one faster |
| Use | The kernel trace shows that the new kernel ran, with its share of launches |

A pass moves the row to the shipped library in one PR, which removes it from the experimental one and removes the row it replaces, unless sizes remain that only the old row serves. `kernel_code_compare` must show that the moved kernels did not change, so the measurements stay valid.

A failure deletes the row. The plan item keeps the figures and the restore point. "Not yet" is allowed only with an open plan item that names the next test.

### Index of removed kernels

Owner, 2026-12-24: there is no library for deprecated kernels. Deleted kernels stay in Git, and one page says what existed, so that nobody writes a kernel twice.

The page is `docs/reference/engines/radiance/REMOVED_KERNELS.md`, one table, written by hand. One line stands for a group that was removed together for one reason. The 6,300 generated variants of step 6 are therefore a few lines: one for each card and family of weight formats.

| Column | Content |
|---|---|
| What it did | operation, and the row names so that a search finds them |
| Format and sizes | weight, activation and cache format; head size, group or other limits |
| Card | gfx1030, gfx1100 or gfx1201 |
| Why removed | not used, upstream is as fast, slower (with the figure), or wrong output |
| Restore point | pull request, last commit that has it, and path |

What goes where, so that nothing is listed twice:

- **Deleted from our libraries:** a line in the index.
- **Moved to an experimental library:** not in the index. Its `rows.toml` lists it, and the page links there.
- **Kernels that lived in an archived patch:** one line that names the patch. The reason and evidence stay in the patch archive's own table.
- **Lab programs:** not in the index.

First entries, from the history:

| Source | Content |
|---|---|
| #2272, #2754 | MXFP4 kernel forms and rows |
| #2708, #2709, and `docs/design/radiance-libr3-row-disposition.md` | rows that no graph reached |
| #2696, #3241, #3477 | packed and FP8 cache formats |
| #3062, #3183, #3194 | the helper's private kernels |
| #3390 | IQR embedding and vocabulary head on the R9700 |
| #3547, #3624 | rows of libr3d-bc: unused, or upstream as fast |
| Patch archive | only the patches that held kernels, for example rad0007, rad0051 to rad0054, rad0065, rad0110 and rad0123 |
| Steps 5 and 6 of this item | the seven rows to delete, and the variants of KSR09 |

From then on, a PR that deletes a kernel adds its line in the same PR. Rule 8 of KERNEL_LIBRARIES.md already asks for a recorded restore point; it now names this page as the place.

**The step for a new model** goes into `docs/guides/RADIANCE_EXTENSIONS.md`, where an unfamiliar container is inspected. When an operation or format has no kernel, look in this order and stop at the first hit:

1. the shipped libraries, ours and upstream's, including limits in our own lists such as `archs.yaml` (KSR12 was such a case);
2. the `rows.toml` of the experimental libraries;
3. the index of removed kernels;
4. only then plan a new kernel.

A restored kernel starts in the experimental library, follows today's rules and is measured again. Old figures are a hint, not proof. A kernel that used the imitation headers is a source of ideas only: new rows may not use them.

## Code Samples & Guidance

```text
# component.toml
experimental = true                     # default false; outputs must be kernels/<name>.so

# runtime_bundle.py
home_for(component) = build/"experimental_home" if component.experimental else build/"radiance_home"
before building: remove build/experimental_home/kernels/*      # a deleted library must not linger
after building:  for c in experimental: refuse if (radiance_home / c.output) exists

# runtime_assets.py
built_from():  skip components with experimental = true
pack():        for each kernel library in the bundle:
                   refuse if its embedded plugin name is an experimental component

# experimental-home --build B --library libr3d-exp --out DIR [--helper-card gfx1030]
check DIR is empty and outside B
copy bin/radiance, radiance_home/bin/bc-serve
link every other file of B/radiance_home
link B/experimental_home/kernels/LIB.so into DIR/radiance_home/kernels/
if helper card: write data/archs.yaml with LIB.so first in that card's plugins
print the kernels list for each arm

# row check, before any timing
a = declared_bands(layout, rank, production_list)
b = declared_bands(layout, rank, [LIB] + production_list)
changed = bands that differ in row, size range or stored form
refuse if changed is empty                      # the candidate would not run
refuse if any changed band is not the named row
refuse if the operations of the two graphs differ, unless the candidate is a new operation

# registration in an experimental library
rows = all rows; if BC_EXP_ROWS is set: keep only those names; unknown name -> configure error
```

```text
# REMOVED_KERNELS.md, form of one line (example from #3624)
| decode attention on the paged cache: attn_decode_h256_gqa6_bf16kv_bc, ... | BF16 cache, head 256, 6 queries a key | gfx1100 | upstream's rows are as fast | #3624; 19a2b2540^:<file> |

# last commit that has it: the parent of the commit that removed it
git log --diff-filter=D --format=%H -1 -- PATH      # a deleted file
git log -S'"ROW_NAME"' --format=%H -1 -- PATH       # a row deleted from a file that stays
git show COMMIT^:PATH | grep ROW_NAME               # must find it
```

## Files

- tools/bigcherry/core/components.py, campaign/runtime_bundle.py, release/runtime_assets.py, a new CLI command for the test home
- engines/radiance/engine.toml
- engines/radiance/components/{libr2d-exp,libr3d-exp,libr4d-exp}/ (new): CMakeLists.txt, component.toml, rows.toml, README.md, rows and units
- engines/radiance/components/{libr2d-bc,libr3d-bc}: rows leave
- engines/radiance/patches/rad0056_b16i8_kv: eight rows leave
- engines/radiance/reference/{shadows.toml,kernel_needs.json}
- .github/workflows/radiance-build.yml: one stage for the experimental libraries
- tools/tests/release: boundaries, shadows, rows file, bundle exclusion
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md (rules 8 and 11, changed with this plan)

- docs/reference/engines/radiance/REMOVED_KERNELS.md (new), KERNEL_LIBRARIES.md (rule 8 names it), docs/guides/RADIANCE_EXTENSIONS.md (order of the search) (step 9)

## Validation

Smallest test that could disprove the design, first: build a fixture component with `experimental = true`, pack a release, and look for it in the archive, the installed tree and the release record. It must be in none. Then place the same library in `radiance_home/kernels` under a harmless name: packing must refuse it.

Step 2, 4 and 5, for each move:
- `kernel_code_compare`, old library against the new pair: no kernel added, changed or missing, apart from the rows listed for deletion.
- Declared graph of every layout and rank that loads the library, before and after: identical in rows, sizes and stored forms.
- Step 5, without a card: qwen4-r9700-iq4r declared with 16/8 selects the same three rows as before the deletion.
- Step 4: list the kernels a helper start loads on the RX 6900 XT for Flash-Next, before and after: identical.

Step 3: a test run with a copy of a shipped row under a new name. The row check must accept that one row, and refuse the run when a second experimental row is active.

No timing run is needed for a move while kernels and selection are unchanged. Declarations on a card need a short lease.

Stop rules: a layout's selection changes; a moved row turns out to be used, in which case it stays and the inventory is corrected; a release contains any experimental file.

Step 9: for every line, the command under Code Samples finds the row at its restore point. The author runs it once and gives the result in the PR; no test in CI, because CI has no full history. Then try it with one real case: search the page for the FP8 cache of Flash-Next and restore the file from the line alone.

## Effort & Risk

- **Build time.** The DeepSeek units compile in every build, as they do today. KSR10 would have skipped them. If the CI stage is slow, building them only when their inputs change can return as a separate decision.
- **#3632 is open** and touches the same libraries. Steps 1 and 2 need not wait for it. #3645 is merged, so its row counts among the rows of libr3d-bc that stay.
- **Taking rows out of rad0056** changes a shipped patch. The compose check must report every edit as applied.
- **Rule change.** Rule 8 said that an unused row is deleted, and counted candidate layouts as use. It now moves the row or deletes it, and production, test and local serving layouts and helpers all count (RSC50). Moving a layout out of production therefore moves no kernel.

## Standards



## Acceptance Criteria

- No row in a shipped library that no production, test or local serving layout and no helper uses, as of the inventory of 24 December with step 5 applied, apart from `ar_twoshot_8rank_exact_host` and the Qwen4 16/8 rows, which the owner released for general use. Expected rows: libr3d-bc 80, libr4d-bc 5, libr2d-bc 6, rad0056 13, plus rows promoted meanwhile.
- No release archive, installed tree or release record names an experimental library; tests hold this.
- One command prepares a test run, and a run in which anything but the named row changed is refused.
- Every experimental row names an open plan item or an owner hold.
- No kernel's code changed by a move, and no layout's selection changed.
- KSR10 is closed as superseded.

- Every kernel removed since 2026-11-20 that is not in an experimental library has a line in REMOVED_KERNELS.md, and its restore point works.
- The new-model guide says to look there before a kernel is planned.

## Notes

2026-12-24 (AEDT): step 9 added on the owner's decision, passed on by the lead: an index, not a library of deprecated kernels.

25 December reconciliation. Step 6 landed in #3673 and step 9 in #3667. Next, bigcherry-4 coordinates libr4d-exp with GLM09 and moves the three Qwen4 16/8 rows there in step 5. Leave packed implementation headers patch-provided. Delete the five unused rows and their instantiations, remove corresponding chain entries, test for dangling chain entries and record the code size delta. Step 8 must count production rows alone when checking a shipped layout.

2026-12-26. Steps 1 to 4, 6, 7 and 9 are done. Left: step 5, now only a deletion, and step 8, the gate; both without a card, and they fit one PR (bigcherry-2, after #3821). The text above about moving three rows to libr4d-exp no longer applies.

## Change Log

- 2026-12-23T22:42:42.320513+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:43:40.799743+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-24T02:36:01.287165+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria, section:notes
- 2026-12-24T02:49:25.650688+00:00 (state-transition): State: pending → in_progress
- 2026-12-24T18:49:49.303195+00:00 (updated-by): Updated: section:steps
- 2026-12-25T10:23:58.602458+00:00 (updated-by): Updated: section:notes
- 2026-12-26T12:35:17.560996+00:00 (state-transition): State: in_progress → completed
