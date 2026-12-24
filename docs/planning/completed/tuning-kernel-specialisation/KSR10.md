---
id: KSR10
order: 0
plan: tuning-kernel-specialisation
state: superseded
created-at: '2026-12-23T01:19:50.189490+00:00'
breadth: ''
skill: ''
created-by: bigcherry-3
priority: P2
work: M
---

# Optional gfx1100 library for rows no layout uses and no other library has

## Description

17 gfx1100 rows are used by no layout, and no other library has them: 14 for GGML block formats, one sparse-sink attention, two rmsnorm-rope round trips. The owner wants the code kept (DeepSeek is deferred, not cancelled) but not in the served library. Move them to an optional library that no shipped layout lists and no release carries. CI compiles it when its sources change. Approved by the owner 2026-12-23.

## Steps

1. GLM11 A1: DONE in #3532. ds41_rows.cpp lists the 17 rows by name. Owner of the steps below: bigcherry-2.
2. Add the `optional` field for components: declaration, build driver, bundle, tests.
3. Move the units, rows and layout sources; libr3d-bc loses them in the same PR.
4. CI: compile it when its inputs change.
5. Later, only when the work resumes: native gfx1100 kernels in place of the shim (GLM11 C5).

## Detailed Solution & Technical Design


### Library

Name: `libr3d-ggml` (GGML block-format weights, which is 14 of the 17 rows). Target gfx1100 only. Row names stay, so a recorded fixture still matches; the `ds41_` part of the one row name that carries it is dropped when the row gets its native unit.

| Moves | From |
|---|---|
| units ds41_ggml, ds41_ggml_mr, ggml_wmma, ds41_sparse, ds41_elem | libr3d-bc wrappers |
| ds41_rows.cpp (17 rows) | libr3d-bc, renamed ggml_rows.cpp |
| GGML layout and the three libquant sources | libr3d-bc |
| shape and fusion hooks these rows use | shared host source, compiled in both; not copied |

It goes behind libr3d-bc and ahead of libr3d when someone lists it. It shares no symbol and no stored form with them, so the order does not matter for other operations.

It still compiles the R9700 sources through the shim headers. That is accepted for this library only: the boundary guard gets its entries moved from libr3d-bc, one for one, and may not gain any. libr3d-bc must not include anything from it.

### Optional components

```
component.toml:  optional = true        # default false

build driver:    a normal build skips optional components; `--component libr3d-ggml` builds one
runtime bundle:  an optional component's output in a release bundle is an error
layout check:    a shipped layout that lists an optional library is an error; a candidate or local one may
build identity:  its sources are not part of a normal build's identity
```

### CI

One more stage in the lane build, compile only, run when the PR touches the component, the shared sources it includes, or the engine pin. The pin is on the list because an upstream change to an included file is the likely way for this code to break. It is not in the release receipt.


## Code Samples & Guidance



## Files

engines/radiance/components/libr3d-ggml/ (new); engines/radiance/components/libr3d-bc/{CMakeLists.txt,ds41_rows.cpp,component.toml}; engine.toml; tools/bigcherry/core/components.py; tools/bigcherry/campaign/{runtime_bundle.py,component_scheduler.py}; tools/bigcherry/release/runtime_assets.py; .github/workflows/{pr-ci.yml,radiance-build.yml}; tools/tests/release/test_kernel_library_boundaries.py.

## Validation

Smallest disproving test: build both libraries and compare the old libr3d-bc with the new pair using kernel_code_compare (it reads several libraries as one side). Nothing may be added, removed or changed.

Then: the listing of every configured XTX layout is identical; the 17 rows load and are selected when the library is listed (one card, recorded fixture, no worse than before the move); a normal build and a release bundle do not contain the library; a layout naming it fails the shipped-layout test.

Stop rule: if a served row turns out to need a moved unit, that unit stays in libr3d-bc and the item records why.

## Effort & Risk



## Standards



## Acceptance Criteria

- libr3d-bc has none of the 17 rows, their units or the libquant sources.
- The optional library compiles in CI when its inputs or the pin change, and at no other time.
- It is in no release bundle and no shipped layout.
- No kernel's code changed by the move.

## Notes



## Change Log

- 2026-12-23T01:19:50.189490+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T01:21:27.098239+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-24T02:49:30.061897+00:00 (state-transition): State: pending → superseded
