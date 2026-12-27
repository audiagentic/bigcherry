---
id: KSR08
order: 1
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-22T23:07:40.644460+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P0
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
- [x] PR 1: shared headers to kernel-shared.
- [x] PR 2: host side in libbc_moe_host.so (#3555).
- [x] PR 3: one library per card (engine-built by `engine-targets`; moe-remote lists both its worker and its host library there).
- [ ] PR 4: helper settings type to kernel-shared.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

All three libr*d-bc builds still compile shim/bc_helper_config.cpp. The boundary test also records r3_moe_settings.h and the worker, fixture and mock includes. Move the .cpp and .h to kernel-shared/helper-config, keep one settings instance per plugin and keep the setter ABI. Replace the fixture's dependency on the XTX settings implementation with a check of the installed helper config, then the engine snapshot when unset. Remove the matching exceptions and require no helper crossings. Check the worker test with unset, set and overwritten values and verify each plugin still exports the setter. No model for this relocation. Update KERNEL_LIBRARIES.md and the helper README. The W4 contracts are step 5 of [KSR05](KSR05.md).

## Detailed Solution & Technical Design

Designed by bigcherry-3, implemented by bigcherry-4, reviewed by bigcherry-3. Four PRs, in order; PR 4 may go at any time. Where the code does not match a statement here, stop and ask: do not choose.

### Result

| Built | Card | Holds |
|---|---|---|
| kernels/libr3moe.so | gfx1201 | mailbox kernels |
| kernels/libr3moe_gfx11.so | gfx1100 | the same source for its card |
| helpers/libbc_moe_host.so | none | host side of the hand-off (moe_remote_hook.cpp), one instance a process |
| helpers/r3_moe_worker | gfx1030, gfx1100, gfx1201 | helper process, unchanged; an executable, not a kernel library |

(Paths under radiance_home/.) No gfx1030 mailbox library, no alias for the old name, no fallback to another card's library.

### Decisions and why

1. **Host side in its own shared library, loaded once** (lead). Both kernel libraries link to it; the loader maps a shared dependency once per process. The engine keeps finding the factory with dlsym on a mailbox library's handle, because dlsym on a handle also searches its dependencies. Shown 2026-12-23 with RTLD_NOW and RTLD_LOCAL, the engine's flags: one factory through either handle, each rank's seal in its own library, one ledger, nothing visible to other libraries. Shown with the real code too: moe_remote_hook.cpp of a main build linked as its own library, libr3moe linked to it, r3_moe_factory_bind_test passes, no kernel changed.
2. **It lives in radiance_home/helpers/, not in a new directory.** The installer refuses an archive member outside its known directories (release_archive.cpp:99-106), and the bc-release that installs a bundle is the older one already on the machine. helpers/*.so is accepted by every released installer; a new lib/ would not be. It cannot be in kernels/: the engine opens every .so there as a plugin.
3. **The C++ installer does not require the new file** (release_archive.cpp:230 list unchanged): it also verifies older releases on rollback, which lack it. The Python packager does require it.
4. **The rank tells the host side which kernels to start.** Only a row's init calls r3_moe_mailbox_device, and it runs in the library of that rank's card, so it passes that library's launch table. The engine needs no choice per rank.
5. **moe_remote_hook.cpp stays where it is.** Only headers the kernels need move.
6. **moe-remote leaves the kernel-library guard because it stops building one**, not by an exception. PR 3 adds the opposite rule: moe-remote may not use a library's directory or the shim.

### PR 1: shared headers (no behaviour change)

Move with git mv, contents unchanged except include lines:

| From components/moe-remote/ | To components/kernel-shared/ |
|---|---|
| moe_w4_gemv_rows.h, moe_w4_decode.h, w4_gemv_bands.h, w4_gemv_bands/ | w4/ |
| moe_remote_shm.h, consumption_ring.h, step_ticket_kernel.h, mailbox_completion.h | mailbox/ |
| moe_remote_hook.h, split: see below | mailbox/mailbox_device.h and moe-remote/moe_remote_hook.h |

mailbox_device.h takes, in the present order: R3MoeShadowLayerStats, R3MoeShadowFirst, StepTicket, ConsumptionStamp, R3MoeOwnerBinding with its three inline functions, the forward declaration of ConsumedRecord, R3MoeMailboxDevice, and the declarations of r3_moe_hook_for_owner and r3_moe_mailbox_device. moe_remote_hook.h includes it and keeps the rest (drain snapshot, admission, owner upload, ticket and seal launch).

Includes: consumption_ring.h and mailbox_completion.h include mailbox_device.h instead of moe_remote_hook.h. Users keep including by basename; add `${CMAKE_CURRENT_LIST_DIR}/../kernel-shared/mailbox` and `/w4` to the include directories, in: moe-remote/CMakeLists.txt (every target that now has CMAKE_CURRENT_LIST_DIR: put it once in a directory-scoped include_directories before the first target), serving/CMakeLists.txt and serving/bc_experts.cmake (which name moe-remote for moe_remote_shm.h). The three files in serving/v2 that include "../../moe-remote/moe_remote_shm.h" take "../../kernel-shared/mailbox/moe_remote_shm.h". libr2d-bc's three files take "../kernel-shared/w4/...".

Paths that name a moved file: engine.toml repo-inputs (add every moved file, w4_gemv_bands.h included; test_build_identity_inputs.py says what is missing), model_constant_guard.toml (8 entries for moe_remote_shm.h), the wire-constants of moe-remote/component.toml (an entry may not contain "..", so write "kernel-shared/mailbox/moe_remote_shm.h::kMagic = ..." and let component_coupling.py look for the file under the component, then under its parent directory; test_component_coupling.py:86-90 follows), tools/tests/release/built_rows.py:49, tools/tests/patch/test_radiance_expert_form_abi.py:23, tools/lab/radiance/w4_gemv_bands.py:21-22, gemv-rows-bench.hip:20, w4_small_rows_ab.hip, route-completeness/*, test_w4_gemv_block_order.py:8, test_w4_gemv_contract_isa.py:15, and comments in the libr*-bc sources and READMEs that give the old path. Find the rest with `git grep -nE 'moe-remote/(moe_w4|w4_gemv|moe_remote_shm|consumption_ring|step_ticket|mailbox_completion)'`; docs/evidence, docs/archive, docs/releases, experiments and archived patches stay as written.

Guard: remove the four `libr2d-bc/... -> moe-remote/...` entries. moe-remote's own entries stay until PR 3 and 4.

### PR 2: the host library (libr3moe still one library for three cards)

mailbox_device.h gains:

```
struct R3MoeMailboxLaunch {                     // the two kernels the host side starts itself
    uint32_t struct_size;                       // sizeof(R3MoeMailboxLaunch)
    int (*ticket)(const R3MoeMailboxDevice*, StepTicket, void* stream);
    int (*seal)(const R3MoeMailboxDevice*, StepTicket, void* stream);
};
extern "C" int r3_moe_mailbox_device(uint64_t hook, int rank, int world_size,
                                     const R3MoeMailboxLaunch* launch, R3MoeMailboxDevice** out);
```

R3MoeMailboxDevice gains, as its last field, `uint32_t fuse_stage`. It is read on the host only (the block is a kernel's host instance, never a kernel argument), so no kernel changes.

New header moe-remote/rank_launch.h, no HIP, so that a CPU test can use it:

```
class RankLaunch {                              // one a rank, inside RankState
    const R3MoeMailboxLaunch* table_ = nullptr;
public:
    int install(const R3MoeMailboxLaunch* t):
        if !t or t->struct_size != sizeof(*t) or !t->ticket or !t->seal: return RAD_E_INVAL
        if table_ and table_ != t: return RAD_E_STATE       // one rank, two libraries
        table_ = t; return RAD_OK
    int ticket(dev, value, stream) / seal(dev, value, stream):
        return table_ ? table_->ticket(...) : RAD_E_STATE
    void reset(): table_ = nullptr                           // with the rank's other resources
};
```

moe_remote_hook.cpp:
- r3_moe_mailbox_device: inside the bootstrap rank lock, directly after hipGetDevice and before the `if (s.ready)` test: `if (const int rc = s.launch.install(launch); rc != RAD_OK) return rc;`. It thus runs on every call, first or later.
- before s.ready = true: `s.dev.fuse_stage = bc_engine_settings_snapshot().fuse_stage;`
- the ticket path (now r3_moe_ticket_launch(dev, value, stream), called outside g.mu) and rank_done_ticket call s.launch.ticket and s.launch.seal. Take a pointer to the RankState's launch under the lock, as dev is taken today.
- where the rank's device memory is freed: s.launch.reset().
- log text stays "libr3moe: ...", word for word.

moe_mailbox_ops.hip: drop "../serving/bc_engine_settings.h"; line 1112 reads d->fuse_stage; r3_moe_ticket_launch and r3_moe_seal_launch become file-local and fill `static const R3MoeMailboxLaunch kLaunch`; mailbox_init passes &kLaunch. Their declarations leave moe_remote_hook.h.

moe-remote/CMakeLists.txt, before rad_add_plugin(libr3moe ...):

```
add_library(bc_moe_host SHARED ${CMAKE_CURRENT_LIST_DIR}/moe_remote_hook.cpp)
set_target_properties(bc_moe_host PROPERTIES OUTPUT_NAME bc_moe_host CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/radiance_home/helpers
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${r3moe_sdk_lib}")
target_link_libraries(bc_moe_host PRIVATE radiance::abi ${RAD_HIP_RUNTIME} Threads::Threads ${CMAKE_DL_LIBS})
# libr3moe: moe_remote_hook.cpp leaves SOURCES
target_link_libraries(libr3moe PRIVATE bc_moe_host)
set_target_properties(libr3moe PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/../helpers;${r3moe_sdk_lib}")
```

- Without BUILD_WITH_INSTALL_RPATH, CMake writes the build directory into the library: it works here and leaks a host path into the release.
- Do not add -Wl,--no-undefined: rad_event_* come from the engine executable at load, as today.
- moe_remote_hook.cpp is compiled today as gnu++20 with __HIP_PLATFORM_AMD__=1, RAD_HAVE_HIP=1 and the include directories moe-remote, abi and rad_include: bc_moe_host gets the same.

Files that carry the library: component.toml outputs adds "helpers/libbc_moe_host.so"; runtime_bundle.py:246 needs no new target (libr3moe depends on it); runtime_assets.py RUN_MANIFEST adds ("radiance_home/helpers/libbc_moe_host.so", True); the fake bundles in test_bu01_runtime_assets.py, test_ci_bundle.py and test_bump_gates.py add the file; tools/lab/radiance/fastbuild.sh installs it.

rad0002 does not change in this PR: the factory is found through libr3moe's handle.

Tests:
- new r3_rank_launch_test (host only, declared in component.toml): two tables with different functions installed on ranks 0 and 1; each rank's ticket and seal reach its own; the same table again is accepted; another table on a rank is RAD_E_STATE; null, wrong size and a missing function are RAD_E_INVAL; after reset the rank refuses.
- r3_moe_factory_bind_test unchanged except the new argument of r3_moe_mailbox_device (pass a valid table and, separately, null). It now also proves that dlsym on the plugin's handle reaches the host library.
- new tools/tests/release/test_moe_host_library.py on a built tree (skips without one, as test_libr3d_bc_own_rows.py does): readelf shows libr3moe.so NEEDED libbc_moe_host.so and a RUNPATH of only the two directories above, no path of the build tree in either library, libbc_moe_host.so has no .hip_fatbin, and its undefined symbols include no r3_moe_ name (it has two if the launch table is not used: r3_moe_ticket_launch and r3_moe_seal_launch).

### PR 3: one library per card

New component components/libr3moe, by git mv from moe-remote: moe_mailbox_ops.hip, mailbox_inverse_kernel.hip, mailbox_inverse_kernel.h, mailbox_add_rows_grid.h, moe_mailbox_plugin.cpp, moe_mailbox_lifetime_test.cpp, moe_factory_bind_test.cpp. Plus CMakeLists.txt, component.toml, README.md.

```
# components/libr3moe/CMakeLists.txt, included by moe-remote/CMakeLists.txt right after bc_moe_host, before include(CTest)
function(bc_add_mailbox_library name card)
  rad_add_plugin(${name} kernels SOURCES moe_mailbox_plugin.cpp
    HIP_SOURCES moe_mailbox_ops.hip mailbox_inverse_kernel.hip GPU_TARGETS ${card} INCLUDES ...)
  target_compile_definitions(${name} PRIVATE BC_MAILBOX_NAME="${name}" BC_MAILBOX_CARD="${card}")
  # link, RPATH and HIP standard as in PR 2
endfunction()
bc_add_mailbox_library(libr3moe gfx1201)
bc_add_mailbox_library(libr3moe_gfx11 gfx1100)
```

- Use full source paths (CMAKE_CURRENT_LIST_DIR). The cards are written out: the guard reads them.
- rad_add_plugin appends a -cuid option to the source files, so both libraries' units get both options and the last one wins. Harmless (separate files), but the bytes of the libraries differ from before; compare with kernel_code_compare.py, not with a hash.
- #3514 compiles two diagnostic kernels only with -DBC_MOE_REMOTE_DIAG, which it passes from CMAKE_CXX_FLAGS to the HIP units of libr3moe. Do that inside bc_add_mailbox_library, so both libraries get it: a library without it in a diagnostic build lacks two operations the engine declares.
- moe_mailbox_plugin.cpp: rad_plugin_info uses BC_MAILBOX_NAME and BC_MAILBOX_CARD in place of "libr3moe" and R3MOE_TARGETS.
- component.toml: targets = ["gfx1100", "gfx1201"], outputs the two libraries, [test] r3_moe_mailbox_lifetime_test and r3_moe_factory_bind_test, [coupling] with only what these files use. moe-remote's outputs become the worker and the host library, its two tests and their coupling entries leave it. R3MOE_TARGETS stays for the worker.
- r3_moe_factory_bind_test takes both libraries as arguments, runs its present body for each, and asserts that dlsym of BC_MOE_REMOTE_OPEN_SYMBOL gives the same address through both handles.

Built in the engine tree, like moe-remote. Replace the name test by a declaration:
- components.py: [build] also accepts `engine-targets` (list of strings), field Component.engine_targets, default (). moe-remote: ["r3_moe_worker"]; libr3moe: ["libr3moe", "libr3moe_gfx11"].
- runtime_bundle.py: component_build_dir gets the keyword `in_engine_tree: bool = False` in place of `name == "moe-remote"`; its callers pass bool(component.engine_targets). Lines 221, 225, 244-246 and 341 test component.engine_targets; the label filter is f"component-{name}". libr3moe's CMake labels its two tests "component-libr3moe", as moe-remote does for its own. Line 232 (serving contract edition) keeps the name test.
- engine.toml [components] adds libr3moe before moe-remote; the component lists in test_component_coupling.py:17, test_bu01_runtime_assets.py:33 and :127 and test_runtime_bundle_stages.py:50-52 follow; radiance-build.yml:269 "component:moe-remote,serving" becomes "component:libr3moe,moe-remote,serving".

rad0002, edit in place, in bc-remote-open-generation:

```
const Plugin* bc_moe_plugin = nullptr;
for (const char* name : {"libr3moe", "libr3moe_gfx11"})      // either reaches the one host library
    if (!bc_moe_plugin) bc_moe_plugin = reg_->plugin(name);
```
Update its guard and the two comments. The message at line 880 ends "; is the mailbox library of every engine card in server.kernels?".

bc-serve: archs.yaml gets `mailbox: libr3moe.so` on gfx1201 and `mailbox: libr3moe_gfx11.so` on gfx1100, none on gfx1030. ArchInfo gets std::string mailbox (absent: empty). serving.cpp:1440-1452: in the loop over layout.engine_groups collect each card type's mailbox stem once, in rank order; with helpers, append them after all plugins and before libref; a card type with the engine role and no mailbox entry throws "archs.yaml: <card> has no mailbox library". The present refusal then names the missing library before anything loads.

Configs (server.kernels, same position in the list):
- libr3moe -> libr3moe_gfx11: flashnext-tp2xtx, flashnext-tp2xtx-r9700.
- unchanged: the 7 R9700 configs with helpers.
- remove libr3moe: qwen4-tp2-xtx-iq4r, qwen4-tp2-xtx-iq8r, glimmer15-tp2-xtx-iq8r, glimmer15-tp3-iq8r, nemochonk-tp3-xtx, candidates/nemochonk-tp3-pair, -pair-2x1m, -three. Safe: all of its ops, moe_route_observe included, are declared only while a generation is open (bc_moe_remote_block.h).

Tools and tests: expert_layout_ab.py:26, qwen4-multigpu/prepare_arms.py:85 and test_qwen4_whole_expert_arms.py:34 drop it (helper-less XTX); own_rows_output_compare.py:31 takes both; native_helper_{iqr,mx,w4}_declare_test.cpp drop it from their lists (a helper does not load it) and the CMake foreach at line 199; mailbox-add-rows-bench.hip, mailbox-publish-bench.hip include paths; model_constant_guard.toml:39; test_bu01_kernel_units.py COMPONENT; test_bu01_path_gate_integration.py:67; test_radiance_patch_packages.py:821 (ops path; hook path stays); the fake bundles; fastbuild.sh. Regenerate the model config pages and ENHANCEMENTS.md with their generators, do not edit them.

Guard (test_kernel_library_boundaries.py):
- read each `rad_add_plugin` or `bc_add_mailbox_library(NAME CARD)` call and require one card per library name; delete KNOWN_MULTI and the `!= "moe-remote"` special case.
- remove moe-remote's entries that end in serving/: they go because the directory builds no kernel library.
- add: no reference from moe-remote to libr*/ or shim/, except the entries PR 4 removes, listed as KNOWN_HELPER.

### PR 4: the helper settings type

git mv shim/bc_helper_config.h and shim/bc_helper_config.cpp to components/kernel-shared/helper-config/. Users: libr3d-bc/r3_moe_settings.h, the CMake of libr2d-bc, libr3d-bc and libr4d-bc (one compiled source each), moe-remote's worker_plugin_config.h, helper_plugin_fixture.cpp, helper_plugin_mock.cpp, engine.toml repo-inputs.

helper_plugin_fixture.cpp stops including libr3d-bc/r3_moe_settings.h: it returns bc_r4d_helper_config() if set, else the settings from bc_engine_settings_snapshot(), written in the fixture. The dlsym setter bc_r4d_configure_helper stays exactly as it is; removing it is KSR06 step 3.

Claim the three CMake lines with their owners first (TASKS.md). Removes from KNOWN: three `-> shim/bc_helper_config.cpp`, `libr3d-bc/r3_moe_settings.h -> shim/bc_helper_config.h`, and all of KNOWN_HELPER.

## Code Samples & Guidance

Selection on a mixed engine, no new code: each rank skips a library without code for its card, so rank 0 (gfx1100) inits its rows from libr3moe_gfx11 and rank 2 (gfx1201) from libr3moe; both inits reach the one host library, each with its own launch table.

| Failure | What happens |
|---|---|
| hand-off off | nothing opens; no mailbox library needed |
| helpers configured, a card's library not listed | bc-serve refuses before start and names it |
| engine started without bc-serve, library missing | the ops are not declared; the engine's present message, start fails |
| libbc_moe_host.so missing | the kernel library does not load, the loader names the file |
| host and kernel library of different builds | struct_size or symbol mismatch: refused at the first row init |

## Files

Listed per PR above.

## Validation

Every PR: component tests, tools/tests with test_compose_check included (needs ROCM_PATH; do not deselect it), the boundary guard with fewer entries and none added, and

```
tools/lab/radiance/kernel_code_compare.py OLD/libr3moe.so NEW/libr3moe.so                                     # PR 1, 2
tools/lab/radiance/kernel_code_compare.py OLD/libr3moe.so NEW/libr3moe.so,NEW/libr3moe_gfx11.so --drop-card gfx1030   # PR 3
```
with OLD from main at the PR's merge base, exit 0. OLD must contain #3514. PR 1 and 4 run it for libr2d-bc, libr3d-bc and libr4d-bc as well.

| PR | Accept | Stop and report |
|---|---|---|
| 1 | no kernel changed; four guard entries gone | a moved header needs a content change beyond includes |
| 2 | r3_rank_launch_test, factory bind and library tests pass; one card start of flashnext-4gpu: same greedy reply as main | the factory is not found through the plugin's handle; any changed kernel |
| 3 | one card per library; both libraries give the same factory address; `bc-serve explain` for all 28 configs lists the expected libraries, and refuses flashnext-tp2xtx with the old name; test_moe_host_library.py also asserts that a stock build of either library has no symbol containing mask_ref or shadow_rows; card runs below | a config needs a library its cards do not explain; the installer test refuses the bundle |
| 4 | four guard entries and KNOWN_HELPER gone; helper plugin tests pass | the fixture test cannot pass without the library's header |

Cards, for PR 3 only: flashnext-4gpu (R9700 engine) and flashnext-tp2xtx (two XTX engine), main and PR alternating off/on/on/off, one lease per start. Same greedy reply; decode ms per step and time to first token within main's own spread. Install the PR's bundle once with the bc-release of the release then current. From the flashnext-tp2xtx start and one start of flashnext-tp2xtx-r9700, export /graph and refresh their entries in tools/tests/release/fixtures/shipped_graph_selections.json (shipped_graph_selections.py): they still name the attn_*_h256_gqa12_fp8kv rows removed in #3477.

Not covered: an engine with mixed cards and a helper has no config; the two-library case is proven card-free only. Say so in the PR.

## Effort & Risk

PR 1 M, PR 2 M, PR 3 L, PR 4 S. The risk is in delivery, not in kernels: a new file every bundle must carry (PR 2) and a library name in configs (PR 3). A user's own XTX config with helpers that lists libr3moe is refused at start with the name to use; put that in the release note of PR 3.

Titles: PR 1 and 4 refactor(radiance), PR 2 and 3 fix(radiance). PR 2 and 3 are not auto-merged: review, then the card runs.

## Standards

docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 1, 2, 5, 6, 9 and 10.

## Acceptance Criteria

Each mailbox library carries one card; none has a gfx1030 build. No kernel library includes a helper or serving header; moe-remote uses only kernel-shared of the kernel side. KNOWN_MULTI and KNOWN_HELPER do not exist and KNOWN has no moe-remote entry. No kernel changed. Both card runs pass.

## Notes

Tool for every PR: tools/lab/radiance/kernel_code_compare.py (this item's design PR). Checked on 2026-12-23 against #3477: libr3d-bc, libr4d-bc, libr2d-bc, libr3moe and libr4d have no changed kernel, only the named removals.

Left out on purpose: the dlsym setter (KSR06 step 3). The diagnostic kernels are #3514 (KSR06 step 5), reviewed 2026-12-23: a stock build loses exactly the two on each card and no other kernel changes; a diagnostic build equals the main before it.

PR 1 (shared headers) checked on 2026-12-23: kernel_code_compare.py against a lane build of the branch point gives 0 changed, removed or added for libr3moe (gfx1030, gfx1100, gfx1201), libr2d-bc, libr3d-bc and libr4d-bc; component tests and tools/tests pass; the four libr2d-bc guard entries are gone. Two additions beyond the listed paths: test_w4_gemv_block_order.py, w4_small_rows_ab.sh and route-completeness/run.sh needed the new include directories.

PR 2 card-free checks on 2026-12-23: lane build and component tests pass (r3_rank_launch_test and r3_moe_factory_bind_test ran); libr3moe kernels unchanged on all three cards against the PR 1 build; test_moe_host_library.py passes on the built tree. The linker lists the ROCm directory twice in libr3moe's RUNPATH; the test compares distinct directories.

## Change Log

- 2026-12-22T23:07:40.644460+00:00 (created-by): Created by bigcherry-3
- 2026-12-22T23:08:13.559012+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-23T02:39:00.853793+00:00 (updated-by): Updated: section:notes
- 2026-12-23T03:22:44.198553+00:00 (updated-by): Updated: section:steps
- 2026-12-23T03:22:44.289098+00:00 (updated-by): Updated: section:notes
