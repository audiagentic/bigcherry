---
id: KSR09
order: 0
plan: tuning-kernel-specialisation
state: completed
created-at: '2026-12-23T01:19:50.099033+00:00'
breadth: ''
skill: ''
created-by: bigcherry-3
priority: P1
work: L
---

# Build only the kernels a configured layout can launch

## Description

Our kernel libraries compile far more kernels than any configured layout can launch: 9,164 in libr3d-bc, 3,961 in libr4d-bc and 1,126 in libr2d-bc at bc-radiance 2120.6.0. Most come from template lists that cover every weight format upstream's converter can write. Build only what a configured layout can ask for, derive that set from the layouts, and make sure nothing falls to the CPU reference library unnoticed. Requested by the owner 2026-12-23. Follows KERNEL_LIBRARIES.md rule 8.

## Steps

1. Tool `kernel-reach`: from layouts to the weight formats, rows and kernels they can launch (one PR, no kernel change). Owner codex-rum64-212.
2. Engine check, patch rad0134: when serving on a device, a band that resolves to the reference library stops the start. Upstream checks whole operations only. One PR, before any removal. Owner codex-nck13, first of all steps.
3. libr4d-bc: IQR formats. Owner codex-rum64-212, who also owns kernel-shared/iqr.
4. libr3d-bc: IQR formats, the same shared file, after step 3. Owner bigcherry-2.
5. libr2d-bc: DONE in #3531 (codex-nck13). The collective kernels left with the generated quantiser unit.
6. Read the tool's report again after GLM11 classes A and B. Decide then whether any template family left is worth a second pass.

## Detailed Solution & Technical Design

### What the counts are made of

Counted from one main build of 2026-12-23 (libr3d-bc 8,280, libr4d-bc 3,958, libr2d-bc 1,154; the release counts differ slightly).

| Library | Largest group | Kernels | Reachable by format | Not reachable |
|---|---|---|---|---|
| libr4d-bc | IQR GEMM and embedded forms, 45 formats | 3,280 | 191 (2 formats) | 3,089 (78% of the library) |
| libr3d-bc | the same shared source, plus IQR experts | 3,417 | 211 (2 formats, and 1 for experts) | 3,206 (39%) |
| libr2d-bc | kernels of the generated quantiser unit, mostly all-reduce | about 694 | 0: a helper card runs no collective | removed in #3531: 1,388 entries, a function and a descriptor for each kernel; 4 native kernels added |

The formats are read from the containers the layouts name (21 shipped layouts, 7 candidates, 8 local). Only three IQR formats occur: the 4-bit table with bf16 scales (27B drafter), and the computed trellis with one f32 scale a row at 5 bits (Qwen4 IQ4R, dense weights) and at 4 bits (its experts). So the form list is per unit: dense GEMM needs the first two, the expert unit only the last. libr4d-bc has no IQR expert unit; its W4 expert unit (`r4d_moe.hip`) is not in this table and stays. Each format costs 45 to 122 kernels: up to 8 step sizes x 2 wave counts x gated or not x chained or not, and the tiles.

The rest of libr3d-bc is not this item's work: the GGML and sparse units move out (KSR10), and most other units leave with GLM11 classes B to D.

**Launch trace (2026-12-23, every shipped and local layout, one rank per card type, nothing launched).** libr4d-bc is asked for 37 of its 3,958 kernels, libr3d-bc for 450 of 8,280. None was missing from the build, and the dense IQR formats asked for are the two above. The trace does not see all-reduce kernels, helper workers, or rows the tool could not describe: `gdn` updates, `prefetch_bc`, `gemm_i8a8_multi_m16_bc`, the fused gate attention, the two gate quantisers, and the IQR experts, whose launcher refused. So 450 is a lower bound, and a kernel absent from the trace is not proof that it is unused. The candidates were listed but not traced.

**Helper rows are not in these counts, and they stay.** An R9700 is the helper in flashnext-tp2xtx and flashnext-tp2xtx-r9700 (found by codex-rum64-212); an XTX is one in seven layouts. A helper declares no graph. It asks for `moe_gemm_q`, `moe_gemm_ggml`, `had_quant_act_fp8`, `had_quant_act_i8g` and `gated_had_quant_fp8`, and uses some functions by name. So 37 and 450 are not what the libraries need, and no row serving one of these operations is removed on a listing or trace. The 3,089 above does not change: all 3,280 kernels of that group take a dense IQR weight format, which none of these operations uses in libr4d-bc.

### Decision: cut by weight format, not by step size

A weight format is fixed when the model loads. The library can refuse it at selection, and the next library in the list is asked. Step size, context depth and chaining change from launch to launch: selection does not see them, so a kernel missing there fails a running request. So a kept format keeps all its step, wave, gated and chained variants. This gives up a few hundred removals for a failure that can only happen at load. A cut inside a format is allowed only on something the row's constraints or layout hook can see (N, K, group, head size).

### How a build knows what is needed

```
layouts (shipped, candidates, --extra-config FILE...)          card needed: one short lease per card type, no launch
      | kernel-reach collect
      v
engines/radiance/reference/kernel_needs.json                   committed; the only input of a build
      | CMake configure: gen_needs.py
      v
<build>/bc_needs_iqr.h :  #define BC_IQR_FORMS(X) X(kTable, 4, 0, 0, 0, kBf16) X(kTrellisMad, 4, 0, 16, 0, kRowF32) ...
```

- `kernel_needs.json` holds, per card and library: weight formats, rows, and a digest of what it was made from (the fields of each layout that change a declaration, and each container's encoding table). It names no model, layout, path or machine. An entry's `from` is only `shipped`, `candidate` or `local`.
- **Local layouts.** CI and a release build cannot see them. The person who releases runs `kernel-reach collect --extra-config`, and the result is in the committed file with `from: local`. A local layout added later is still safe: a format that is not built falls to upstream's library if that has it, otherwise the start stops with the format's name and the command to run.
- **Stale file.** A test without a card recomputes the digest from the shipped and candidate layouts and fails when one changed. Containers are not in CI, so their encoding tables are part of the file and are checked at release on the host.
- It extends `shipped_graph_selections.json` (rows and bands per shipped layout), which is refreshed by the same command. One tool, no second list.

### Refusing an unbuilt format

Today the rows use upstream's layout hook, which accepts every format in upstream's list. With a shorter list that hook would still say yes and the launch would fail. So the rows get their own hook:

```
int bc_layout_iqr(params, operand, encoding, planes, RadLayout* out):
    rc = r4d_rad_layout_iqr(...)                 # upstream's stored form, unchanged
    if rc == OK and operand is weight or scale and not bc_iqr_built(word(out->dtype)): return UNSUPPORTED
    return rc

bc_iqr_built(w):  true for the words of BC_IQR_FORMS; the same macro instantiates the kernels, so the two cannot differ
```

The GEMM parts file (`bc_iqr_gemm.hip`, compiled in four parts) switches from `R4D_IQR_FORMS` to `BC_IQR_FORMS`. With so few formats one part is enough; delete the other three files.

What then serves an unbuilt format:

| Card | Next library | Formats it has | A format it lacks |
|---|---|---|---|
| R9700 | libr4d | all 45, same stored form | cannot happen |
| RX 7900 XTX | libr3d | 15 | no kernel on this card: the start stops |

### Engine check (step 2, patch rad0134)

Upstream 2.12 already refuses to serve when an operation has no real kernel at all (`rad_gate_reference_kernels` in core/build/startup.cpp; `--debug-accept-reference-kernels` accepts it). Found by codex-nck13. The gap is that it judges the whole operation over all domains: one band with a real kernel, or one real host row, clears every other band. Dropping a kernel can open exactly that gap:

- one band of an operation falls to the reference library while its other bands keep a device kernel;
- every device band is gone, but a CPU library has a real row, so the operation counts as covered.

rad0134 keeps upstream's check and its option, and adds a check for each band:

```
only when a device backend serves (a CPU-only start is unchanged):
    for op in graph, skipping declined LoRA and optional operations as upstream does:
        for band in op.bands:
            skip empty probes with neither host nor device row
            row = band.dom[domain the operation is placed in].row
            if device site and row is absent or reference:                          bad += (op, geometry, band)
            if op is placed on the host only because its device band has no real kernel:  bad += (same)
    if bad: print each line with the libraries that were asked; return RAD_E_NOKERNEL
```

Deliberate host work stays allowed even when the host row is a reference implementation. Flash-Next uses this for embed_lookup_q on disk. The upstream whole-operation check still applies. The patch must tell the two host cases apart from the placement decision, not from a list of operation names. If placement does not record the reason, recording it is part of the patch. Operations with no row at all are optional probes and stay allowed.

Listed on 2026-12-23: every shipped layout on its R9700 and XTX ranks (both XTX ranks), the local layouts and six of seven candidates, 42 listings. No device band is on the reference library, and no operation without a device kernel has a real host row, so the check can be strict. Control: with libr3d-bc left out on an int8 cache the same reading finds 32 to 104 such operations. Not listed: candidate nemochonk-r9700-1m-bf16i8, whose architecture refused the cache type in the bench; check whether that candidate starts at all.

### kernel-reach

`collect`: for every layout and every rank, declare the graph with the layout's own kernel list, step size, cache type, ownership and wire, on a card of that type. Record rows, bands and weight formats.

`trace` (proof, not an input of the build): call every selected row's launcher for every step of its band, seven context depths, and chained and plain, with a recorder in place of the launch function. It gives the exact set of kernels asked for. Rules, from a failed first try that hung a card and stopped another session's run:

- The recorder is linked into the tool in place of the engine's own `hipLaunchKernel` and copy functions. Preloading a library does not work: the engine defines these functions itself and its definition wins.
- The program has no route to a real launch, and it stops before the first launcher call unless the function a plugin would bind to is the recorder. This is tested with all cards hidden.
- Run it only when no other session measures on any card.

`check`: fails when a traced kernel is missing from the built library, or a built IQR format is not in the needs file.

Helper cards declare no graph. Their needs are the functions the helper calls (its import list) and the expert format of the layouts with helpers. A helper unit is cut only when no such function reaches it.

### libr2d-bc (done)

The quantiser unit was compiled from a source that also holds the fused all-reduce kernels. This card is only a helper, so none could run. #3531 replaced the unit with a native quantiser and the all-reduce kernels left with it. The generated MoE unit remains and belongs to GLM11.

### Not chosen

- Stripping kernels from the finished binary: the metadata still lists them, compile time is not saved, and a missing one fails at launch.
- A list written by hand: it goes stale without a sign, and the owner ruled it out.
- Building kernels on demand at start: a compiler on every host, and a slow first start.

### Step 2 implementation on Radiance 2.12

A kernel plugin only sees its own candidates. The serving wrapper cannot inspect layout refusals or the placement plan. Keep upstream's gate, including its behaviour on the host backend and during conversion. Check every device-serving rank after planning and before loading weights. Mark a unit when a missing device band forced it onto the host. A disk table already requested on the host is a policy decision. Follow the plan's per-weight sites, including aliases. Zero-copy memory remains a device read.

First disproof is a two-band program with a real kernel for only the first band. A host row, including a reference row, should pass when policy chose it and fail when a missing device kernel forced the placement. Stop before promotion on any unexpected refusal in shipped, candidate or local layouts.

## Code Samples & Guidance

```
kernel-reach collect --card gfx1201 [--extra-config FILE ...]    # writes the card's part of kernel_needs.json
kernel-reach trace   --card gfx1201 --layout NAME                # kernels asked for, nothing launched
kernel-reach check   --library build/kernels/libr4d-bc.so        # card-free
```

## Files

tools/bigcherry/engine_adapters/radiance_kernel_reach.py (new), tools/bigcherry/cli; engines/radiance/reference/kernel_needs.json (new); engines/radiance/components/kernel-shared/iqr/{bc_iqr_gemm.hip,iqr_rows.cpp,iqr.cmake,gen_needs.py}, bc_iqr_gemm_p1..p3.hip (deleted); libr3d-bc's IQR expert unit; engine.toml repo-inputs; managed patch rad0134 for the engine check; tools/tests/release/{shipped_graph_selections.py,test_kernel_needs.py}.

## Validation

Smallest disproving tests, in order:
1. Engine check, card-free on built graphs: (a) one band on the reference library, the others real: upstream's check passes, rad0134 refuses; (b) no device kernel but a real host row: the same; (c) an operation placed on the host on purpose, even with only a reference host row and a working device row: both pass; (d) a CPU-only start: unchanged. Then on a card: a layout with our library left out of the list on a bf16_i8 cache must stop and name the operations, and the unchanged layout must start.
2. One format removed from libr4d-bc, a container that uses it: the listing must show libr4d's row, the same stored form, and equal output bytes on one replayed case.
3. The same on the XTX with a format libr3d lacks: the start must stop before weights load.
4. Trace of every configured layout against the reduced library: no kernel missing.

Every removal PR: kernel_code_compare shows only removals (and the replaced parts files' kernels unchanged); the listing of every configured layout and rank is identical in rows, bands and stored forms. For layouts with different cards compare the band cuts of all ranks together: a row can matter only for its cut, as ar_twoshot_8rank_exact_host does. One served start per card type, with greedy text equal.

Stop rules: a listing changes anywhere; a traced kernel is missing; a format cannot be refused at selection.

## Effort & Risk



## Standards



## Acceptance Criteria

- Nothing in the three libraries is built for a dense weight format outside kernel_needs.json. Expert kernels stay: remote helpers select their own operations.
- About 3,090 fewer kernels in libr4d-bc and about 3,200 fewer in libr3d-bc (libr2d-bc: done, about 690 fewer); the PRs state the exact numbers.
- When serving on a device, no device band can be served by the reference library, and no operation can move to the host for lack of a device kernel, without stopping the start.
- No list written by hand, and no model or layout name in the file or the code.

## Notes

Step 2 implemented in rad0134_device_band_gate. The 83 declaration and 133 placement cases passed, including partial reference coverage and a forced move to CPU versus a requested disk gather. The leased 27B BF16/I8 XTX pair passed its startup canary. Without libr3d-bc the engine refused 48 missing bands at declaration. The 42 rank audit in #3543 excludes nemochonk-r9700-1m-bf16i8 because the declaration tool rejected its cache type. See releases/evidence/rad0134_device_band_gate-promotion.md.

The offline kernel-reach collector read 35 layouts and eight containers. It derives dense and expert formats separately. The two Flash-Next TP2 XTX layouts assign a gfx1201 helper. Its five worker operations do not include gemm_nt_q or gemm_nt_q_gated. Keep helper rows and runtime variants until the worker itself proves them unused. On the measured R9700 library all 37 recorded symbols were present. Of 3,280 dense IQR variants, 89 cover the required table format and 102 the required trellis format. The other 3,089 are candidates for step 3. This is format coverage only. Trace mode consumes saved declarations and recorder output. A safe live recorder, fresh all-rank band coverage and fixture refresh remain open. No production kernel has been removed by this tool.

2026-12-24 (AEDT) closed, lead's decision. Steps 1 to 5 are done: `kernel-reach` (#3561), rad0134 (#3545), the dense IQR removal on both cards (#3673: libr3d-bc 8,366 to 5,205 kernels, libr4d-bc 3,958 to 797; docs/evidence/2026-12-24-ksr11-iqr) and libr2d-bc (#3531).

Two criteria were changed at closing. Dropped: "a changed shipped or candidate layout without a refreshed needs file fails a test". #3569 removed that test because it stopped unrelated config changes, and layouts leave the release (RSC52). A missing kernel is still caught at the start by rad0134. Narrowed: the first one, to dense formats, because the expert formats helpers use were kept on purpose.

Step 6 (read the report again) moves to GLM11. Not done and not carried over: the safe live recorder for traces.

## Change Log

- 2026-12-23T01:19:50.099033+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T01:21:27.021563+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-23T01:26:26.885691+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T01:32:35.094825+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T02:07:04.573541+00:00 (updated-by): Updated: section:notes
- 2026-12-23T02:31:34.372873+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-23T03:39:48.259738+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:13:00.513250+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-24T08:13:00.602782+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:14:05.009350+00:00 (state-transition): State: pending → completed
