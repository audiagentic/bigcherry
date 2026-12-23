---
id: KSR09
order: 0
plan: tuning-kernel-specialisation
state: pending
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

1. Tool `kernel-reach`: from layouts to the weight formats, rows and kernels they can launch (one PR, no kernel change).
2. Engine check: a device operation that resolves to the reference library stops the start (one PR, before any removal).
3. libr4d-bc: IQR formats (codex-rum64-212, owner of kernel-shared/iqr).
4. libr3d-bc: IQR formats (bigcherry-2, the same shared file, after step 3).
5. libr2d-bc: collective kernels compiled with the quantiser unit (codex-nck13).
6. Read the tool's report again after GLM11 classes A and B. Decide then whether any template family left is worth a second pass.

## Detailed Solution & Technical Design

### What the counts are made of

Counted from one main build of 2026-12-23 (libr3d-bc 8,280, libr4d-bc 3,958, libr2d-bc 1,154; the release counts differ slightly).

| Library | Largest group | Kernels | Reachable by format | Not reachable |
|---|---|---|---|---|
| libr4d-bc | IQR GEMM and embedded forms, 45 formats | 3,280 | 293 | 2,987 (75% of the library) |
| libr3d-bc | the same shared source, plus IQR experts | 3,417 | 333 | 3,084 (37%) |
| libr2d-bc | all-reduce kernels that come with the quantiser unit | about 550 | 0: a helper card runs no collective | about 550 (half) |

The formats are read from the containers the layouts name (21 shipped layouts, 7 candidates, 8 local). Only three IQR formats occur: the 4-bit table with bf16 scales (27B drafter), and the computed trellis at 4 and at 5 bits with one f32 scale a row (Qwen4 IQ4R). Each format costs 45 to 122 kernels: up to 8 step sizes x 2 wave counts x gated or not x chained or not, and the tiles.

The rest of libr3d-bc is not this item's work: the GGML and sparse units move out (KSR10), and most other units leave with GLM11 classes B to D.

These numbers come from the container encodings and the built kernel lists. The launch trace below has not been run on a card yet, so they are not confirmed by it.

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

The GEMM parts file (`bc_iqr_gemm.hip`, compiled in four parts) switches from `R4D_IQR_FORMS` to `BC_IQR_FORMS`. With three formats one part is enough; delete the other three files.

What then serves an unbuilt format:

| Card | Next library | Formats it has | A format it lacks |
|---|---|---|---|
| R9700 | libr4d | all 45, same stored form | cannot happen |
| RX 7900 XTX | libr3d | 15 | no kernel on this card: the start stops |

### Engine check (step 2)

Today a missing kernel is silent: selection takes libref and the engine serves on the CPU. None of the nine XTX declarations listed so far has such an operation, nor do the three repeated with the bf16_i8 or int8 cache. The R9700 ranks and the remaining layouts are not listed yet: step 2 lists them first. If they are clean too, the check can be strict:

```
after the graph is resolved, on an engine with a device backend:
    for op in graph: for band in op.bands:
        if band.device.row and band.device.row.reference:  bad += (op, geometry, band, why each earlier library refused)
    if bad: print every line of bad; exit before loading weights
```

Operations with no row at all are optional probes and stay allowed. The debug tools that use libref on purpose set the check off explicitly.

### kernel-reach

`collect`: for every layout and every rank, declare the graph with the layout's own kernel list, step size, cache type, ownership and wire, on a card of that type. Record rows, bands and weight formats.

`trace` (proof, not an input of the build): call every selected row's launcher for every step of its band, seven context depths, and chained and plain, with a recorder in place of the launch function. It gives the exact set of kernels asked for. Rules, from a failed first try that hung a card and stopped another session's run:

- The recorder is linked into the tool in place of the engine's own `hipLaunchKernel` and copy functions. Preloading a library does not work: the engine defines these functions itself and its definition wins.
- The program has no route to a real launch, and it stops before the first launcher call unless the function a plugin would bind to is the recorder. This is tested with all cards hidden.
- Run it only when no other session measures on any card.

`check`: fails when a traced kernel is missing from the built library, or a built IQR format is not in the needs file.

Helper cards declare no graph. Their needs are the functions the helper calls (its import list) and the expert format of the layouts with helpers. A helper unit is cut only when no such function reaches it.

### libr2d-bc

The quantiser unit is compiled from a source that also holds the fused all-reduce kernels. This card is only a helper, so none can run. codex-nck13 is replacing that unit with native quantisers (GLM11, KSR06); the all-reduce kernels leave with it. If that is more than one PR away, split the include so that only the quantiser part is compiled.

### Not chosen

- Stripping kernels from the finished binary: the metadata still lists them, compile time is not saved, and a missing one fails at launch.
- A list written by hand: it goes stale without a sign, and the owner ruled it out.
- Building kernels on demand at start: a compiler on every host, and a slow first start.

### Step 2 implementation on Radiance 2.12

The upstream gate checks the whole operation. A real implementation in one band clears a reference fallback in another. A kernel plugin only sees its own candidates. It cannot inspect final choices across libraries, ranks and bands or stop bringup after declaration. A serving wrapper cannot see in-process layout refusals. Keep the upstream gate for conversion and host backend behaviour. Add the device check at the pre-placement engine boundary, after graph-only inspection, before any weights load.

    for every serving rank and each non-declined operation and band
        if device is reference or (device is absent and host is reference)
            report rank, operation, geometry, band, reference plugin and device miss
    refuse with RAD_E_NOKERNEL unless the explicit reference debug flag was set

A real device row plus host oracle, a real host-only row, and a declined optional or LoRA probe remain valid. First disproof is a two-band program with only the second band on a host reference. Stop before promotion if any shipped, candidate or local rank would be refused. Report that selection and repair coverage before enabling the check.

## Code Samples & Guidance

```
kernel-reach collect --card gfx1201 [--extra-config FILE ...]    # writes the card's part of kernel_needs.json
kernel-reach trace   --card gfx1201 --layout NAME                # kernels asked for, nothing launched
kernel-reach check   --library build/kernels/libr4d-bc.so        # card-free
```

## Files

tools/bigcherry/engine_adapters/radiance_kernel_reach.py (new), tools/bigcherry/cli; engines/radiance/reference/kernel_needs.json (new); engines/radiance/components/kernel-shared/iqr/{bc_iqr_gemm.hip,iqr_rows.cpp,iqr.cmake,gen_needs.py}, bc_iqr_gemm_p1..p3.hip (deleted); libr3d-bc's IQR expert unit; engine.toml repo-inputs; one managed patch for the engine check; tools/tests/release/{shipped_graph_selections.py,test_kernel_needs.py}.

## Validation

Smallest disproving tests, in order:
1. Engine check: start a layout with our library left out of the list on a bf16_i8 cache. It must stop and name the attention and store operations. The unchanged layout must start.
2. One format removed from libr4d-bc, a container that uses it: the listing must show libr4d's row, the same stored form, and equal output bytes on one replayed case.
3. The same on the XTX with a format libr3d lacks: the start must stop before weights load.
4. Trace of every configured layout against the reduced library: no kernel missing.

Every removal PR: kernel_code_compare shows only removals (and the replaced parts files' kernels unchanged); the listing of every configured layout and rank is identical in rows, bands and stored forms. For layouts with different cards compare the band cuts of all ranks together: a row can matter only for its cut, as ar_twoshot_8rank_exact_host does. One served start per card type, with greedy text equal.

Stop rules: a listing changes anywhere; a traced kernel is missing; a format cannot be refused at selection.

## Effort & Risk



## Standards



## Acceptance Criteria

- Nothing in the three libraries is built for a weight format outside kernel_needs.json.
- About 2,990 fewer kernels in libr4d-bc, about 3,080 fewer in libr3d-bc and about 550 fewer in libr2d-bc; the PRs state the exact numbers, library size and compile time.
- No device operation can be served by libref without stopping the start.
- A changed shipped or candidate layout without a refreshed needs file fails a test.
- No list written by hand, and no model or layout name in the file or the code.

## Notes



## Change Log

- 2026-12-23T01:19:50.099033+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T01:21:27.021563+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-23T01:26:26.885691+00:00 (updated-by): Updated: section:detailed_solution
