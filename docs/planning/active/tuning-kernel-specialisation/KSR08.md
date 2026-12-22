---
id: KSR08
order: 0
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-22T23:07:40.644460+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# libr3moe: one library per card, host hand-off out of the kernel library, no moe-remote crossings

## Description

Owner, 2026-12-23: library work first; each built library serves one card; shared source is fine; no facades. libr3moe.so carries gfx1030, gfx1100 and gfx1201 today, and moe-remote and the kernel libraries include each other's headers.

Found on main d1fb677de, card-free:
- libr3moe holds two things: the mailbox kernels (moe_mailbox_ops.hip, mailbox_inverse_kernel.hip) and the host side of the hand-off (moe_remote_hook.cpp, about 1,450 lines: shared segment, admission ledger, placement, one live generation for the engine). The second is helper policy inside a kernel library (rule 5).
- The engine opens one generation for all its ranks, through the plugin named libr3moe (rad0002). Two libraries that each carried the host side would each have their own state, so mixed engine cards would not share one ledger.
- The host side launches only two kernels itself: the ticket and the seal.
- gfx1030 is a helper only (archs.yaml roles) and the helper process does not load the plugin: its code there is never used.
- 9 of 28 configs have helpers; their engine ranks are all of one card type. 8 more list libr3moe with no helper and never use it. No config mixes engine cards with a helper today.

## Steps

- [x] Lead agrees the outline (2026-12-23): no alias, no gfx1030 build, helper-less configs drop the library, host side as a component loaded once.
- [ ] Slice 1: shared headers.
- [ ] Slice 2: host side in libbc_moe_host.so.
- [ ] Slice 3: one library per card.
- [ ] Slice 4: helper settings type.

## Detailed Solution & Technical Design

### Result

| Built | Card | Holds |
|---|---|---|
| libr3moe.so | gfx1201 | mailbox kernels only |
| libr3moe_gfx11.so | gfx1100 | the same source, compiled for its card |
| radiance_home/lib/libbc_moe_host.so | none | host side of the hand-off, one instance for all ranks |
| r3_moe_worker | helper process | unchanged |

The suffix follows upstream (libgeneric and libgeneric_gfx11). No gfx1030 build. No library that only forwards to another.

Where the host side goes (lead, 2026-12-23: a component loaded once, not the engine core, unless core is the only place it can work). It can: both kernel libraries link to one host library, and the dynamic loader maps a shared dependency once per process. The engine keeps opening the generation through a loaded mailbox library's handle, because dlsym on a handle also searches its dependencies; rad0002 changes only which library names it looks up. Shown on 2026-12-23 with two libraries, the engine's flags (RTLD_NOW, RTLD_LOCAL) and its exported symbols: the factory is the same function through either handle, each rank's seal reaches its own library, one ledger, nothing visible to other libraries.

The host library is not a plugin: it lives outside kernels/, which the engine scans, so it is not a kernel library without kernels. Each kernel library finds it by a path relative to itself.

Rejected: (a) the host side in both libraries, with mixed engine cards refused: smaller, but splits state and blocks a mixed engine with a helper; (b) the host side in the engine core: about 1,450 lines more for every bump to carry in the core's build; (c) the rows in libr3d-bc and libr4d-bc: fewer files, but puts the helper's memory layout into the override libraries.

### Directories

- components/libr3moe (new): the kernels, plugin table, CMake with one target per card.
- components/moe-remote: helper process, host side, tests. It builds no kernel library, so the guard for kernel libraries no longer covers it; its use of serving's public targets is the allowed direction.
- components/kernel-shared/mailbox: the memory layout both sides read (shared segment, device block, ticket and seal records). No policy.
- components/kernel-shared/w4: moe_w4_gemv_rows.h, moe_w4_decode.h, w4_gemv_bands.h with its table.

### Slices, one PR each

1. Shared headers move to kernel-shared; no behaviour change. Clears the 4 libr2d-bc -> moe-remote edges.
2. The host side becomes libbc_moe_host.so; libr3moe keeps kernels only, still one library. Bundle, release list and installer learn the new file.
3. One library per card; configs, archs.yaml, bundle and release lists follow; configs without a helper stop listing it. Clears KNOWN_MULTI.
4. The helper settings type moves to kernel-shared (moe-remote -> libr3d-bc and shim edges). The dlsym setter itself is KSR06 step 3 and stays there.

Must not touch: the kernels' text, the wire layout (segment version), the helper protocol.

## Code Samples & Guidance

```
# kernel library, one per card; links to libbc_moe_host.so ($ORIGIN/../lib)
row init on rank r (publish, add, inject, ...):
    h = r3_moe_hook_for_owner(...)                         # host library
    r3_moe_mailbox_device(h, r, world, &this_library.launch, &device)
        # launch = { struct_size, ticket, seal }: this card's two kernels the host side starts itself
        # first call for r: store launch, build the device block; later calls: launch must be the same table

# host library, one per process
ticket or seal for rank r:   rank[r].launch.ticket(...) / rank[r].launch.seal(...)
    # both already require rank[r].ready, which only the row init sets

# engine (rad0002)
open: for name in (libr3moe, libr3moe_gfx11): if loaded, open through its handle; stop
    # any one will do: the factory is in the shared host library

# row selection: unchanged. A library without code for rank.card is skipped, so each rank gets its own card's rows
# setting read by a kernel launch today (fuse_stage): copied into the device block when it is built
```

Failure behaviour: hand-off off: nothing is opened, no library is required. Hand-off on and a rank whose card no loaded library covers: its mailbox ops find no row and the declare fails, as today when libr3moe is missing; the message names the library to add. Host library missing or of another build: the kernel library does not load, and a struct_size mismatch is refused. No fallback to another card's library. A size mismatch in the export is refused.

## Files

engines/radiance/components/{moe-remote,libr3moe,kernel-shared,libr2d-bc}, engines/radiance/patches/rad0002_moe_remote_handoff, engines/radiance/{engine.toml,archs.yaml,configs}, components/serving/serving.cpp, tools/bigcherry/campaign/runtime_bundle.py, tools/tests/release/test_kernel_library_boundaries.py.

## Validation

Smallest disproving test, kept as a component test in slice 2: two real libraries linked to the host library, loaded with the engine's flags; one factory, each rank's ticket and seal through its own library, one ledger that drains. If that cannot hold, the split is wrong.

Every slice, card-free: kernel resource records and code for gfx1100 and gfx1201 identical before and after (the compare used for #3477); chosen rows per rank unchanged for every config; the component tests that already exist; the boundary guard with fewer entries and no new ones.

Cards, once, after slice 3: flashnext-4gpu (R9700 engine) and flashnext-tp2xtx (two XTX engine), each off/on/on/off against main: same greedy reply, decode ms per step within the baseline's spread.

Stop rule: any changed kernel, a step time outside the spread, or a change to the wire layout stops the slice and is reported.

## Effort & Risk

Slice 2 carries the risk: about 1,450 lines move to a new file the bundle, the release receipt and the installer must all carry; a missing one stops the start. Slice 3 renames what every XTX helper config lists; the old name stays valid for the R9700, so an XTX config that was not updated is refused at start, not run slowly. Overlap: libr2d-bc is codex-nck13's, libr3d-bc bigcherry-2's.

## Standards



## Acceptance Criteria

Each built mailbox library carries one card. No helper or serving header in a kernel library, and no kernel library header in moe-remote except kernel-shared. KNOWN_MULTI is empty and the moe-remote entries of KNOWN are gone, by moves and not by narrowing the guard. Both card runs pass.

## Notes



## Change Log

- 2026-12-22T23:07:40.644460+00:00 (created-by): Created by bigcherry-3
- 2026-12-22T23:08:13.559012+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
