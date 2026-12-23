---
id: KSR11
order: 0
plan: tuning-kernel-specialisation
state: pending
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
| #3645, NemoChonk up kernel (codex-nck13) | Finish in place: it is reviewed and only the speed runs are open. If they fail, it moves to libr3d-exp instead of merging |
| Qwen4 16/8 rows for the XTX (branch node/rsc46-xtx) | Merge into libr3d-exp, not libr3d-bc |
| NemoChonk down kernel and later | Start in libr3d-exp |

## Steps

One PR each. Steps 1 to 3 in order; 4 to 7 in any order after 3. Proposed owner bigcherry-2 unless named; it owns the libr3d-bc rows and KSR10.

1. **Build seam and release exclusion.** `experimental` field, separate output home, tests that a release cannot contain it. No library yet; tested with a small fixture component. M.
2. **libr3d-exp** with the 17 DeepSeek and GGML rows and `gemm_iq8r_multi_m16_bc`, its rows file, and the CI stage. KSR10 is closed as superseded in this PR. M.
3. **Test home and row check**: the command that prepares a test run and proves which row it used. S.
4. **libr2d-exp**: the four NemoChonk helper rows. S.
5. **libr4d-exp**: the three Qwen4 16/8 rows, taken out of rad0056; the five unused rows of rad0056 are deleted in the same PR. M.
6. **Delete `bc_gemm_iqr_gated`** on both cards, together with KSR09 steps 3 and 4. Owner codex-rum64-212, who owns kernel-shared/iqr.
7. **Lab clean-up**: delete the programs named above and repair links. S. Suitable for a local model.
8. **Gate**: extend the row test so that a row no layout or helper uses fails in a shipped library. Last, when the inventory is clean. S.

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
- a layout outside `configs/candidates/` that lists one fails a test (RSC50). That folder is never in a release.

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

## Validation

Smallest test that could disprove the design, first: build a fixture component with `experimental = true`, pack a release, and look for it in the archive, the installed tree and the release record. It must be in none. Then place the same library in `radiance_home/kernels` under a harmless name: packing must refuse it.

Step 2, 4 and 5, for each move:
- `kernel_code_compare`, old library against the new pair: no kernel added, changed or missing, apart from the rows listed for deletion.
- Declared graph of every layout and rank that loads the library, before and after: identical in rows, sizes and stored forms.
- Step 5 also needs a start of qwen4-r9700-iq4r with 16/8 from the test home: it must select the three moved rows. Without the experimental library the same start must stop with the missing operations named.
- Step 4: list the kernels a helper start loads on the RX 6900 XT for Flash-Next, before and after: identical.

Step 3: a test run with a copy of a shipped row under a new name. The row check must accept that one row, and refuse the run when a second experimental row is active.

No timing run is needed for a move while kernels and selection are unchanged. Declarations on a card need a short lease.

Stop rules: a layout's selection changes; a moved row turns out to be used, in which case it stays and the inventory is corrected; a release contains any experimental file.

## Effort & Risk

- **Build time.** The DeepSeek units compile in every build, as they do today. KSR10 would have skipped them. If the CI stage is slow, building them only when their inputs change can return as a separate decision.
- **#3632 and #3645 are open** and touch the same libraries. Step 1 does not conflict. Step 2 starts after #3645 is merged or withdrawn.
- **Taking rows out of rad0056** changes a shipped patch. The compose check must report every edit as applied.
- **Rule change.** Rule 8 said that an unused row is deleted, and counted candidate layouts as use. It now moves the row or deletes it, and layouts in `configs/`, test layouts in `configs/candidates/`, local serving layouts and helpers all count (RSC50). Moving a layout out of production therefore moves no kernel.

## Standards



## Acceptance Criteria

- No row in a shipped library that no production, test or local serving layout and no helper uses, apart from `ar_twoshot_8rank_exact_host`. Expected rows: libr3d-bc 80, libr4d-bc 5, libr2d-bc 6, rad0056 9, plus rows promoted meanwhile.
- No release archive, installed tree or release record names an experimental library; tests hold this.
- One command prepares a test run, and a run in which anything but the named row changed is refused.
- Every experimental row names an open plan item or an owner hold.
- No kernel's code changed by a move, and no layout's selection changed.
- KSR10 is closed as superseded.

## Notes



## Change Log

- 2026-12-23T22:42:42.320513+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:43:40.799743+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
