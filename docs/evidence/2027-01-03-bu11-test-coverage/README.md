# Test coverage before and after BU11 (3 January 2027)

Collected test IDs per folder at 1df8e3e6e, before this change. "Ran before" is what a hosted job executed.

| Folder | pytest collects | Ran before | How it runs now |
| --- | ---: | --- | --- |
| core | 625 | 475 by unittest discovery | pytest, core job |
| radiance | 51 | 51 | pytest, core job |
| bench | 154 | 66 by discovery, plus `test_reuse.py` by pytest | pytest, core job |
| release | 1040 | 991 by unittest discovery | pytest, patch-area job |
| tuning | 1236 | 1100 by unittest discovery | pytest, patch-area job, one llama.cpp case deselected |
| analysis | 170 | `test_patch_footprint` only | shared tooling step |
| build | 120 | SDK, compile-probe and generated-layout modules | shared tooling step, as before |
| cli | 119 | the three slice modules | shared tooling step, as before |
| hardware | 291 | `test_ai_probe.py` only | shared tooling step |
| integration | 110 | none | shared tooling step |
| profiling | 81 | none | shared tooling step |
| source | 53 | none | shared tooling step |
| experiment, serving, backend, prefill | 20, 20, 13, 5 | none | shared tooling step |
| top-level files | 48 | docs catalog, settings | shared tooling step |

`campaign`, `lab`, `patch` (pytest) and `hygiene` already ran with pytest and are unchanged.

Running everything once found six failures, all hidden by the gaps: four release-figure tests (the repository pages no
longer carry the generated blocks they expected), one feature-status test calling an older command signature, and one
llama.cpp source-mechanics case. The first five are fixed in their fixtures; the last is excluded as llama.cpp-only.

The first hosted run also showed four cases that need the llama.cpp source pin, present on the build host and not in the
core job: two HI18 probe cases and one Vulkan audit case (llama.cpp-only, excluded) and one generated-layout case, which
keeps running in the patch job.
