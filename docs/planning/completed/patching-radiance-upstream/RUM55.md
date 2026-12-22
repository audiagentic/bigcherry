---
id: RUM55
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-19T10:15:51.359357+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Move our kernels out of patches on upstream kernel library files into our own library

## Description

17 managed patches edit files under the upstream libr4d or libgeneric kernel libraries, although the owner direction is native libraries unpatched and our kernels in our own library, listed first, including upstream code and never copying it. Every bump has to re-anchor these edits. Triage against v2.10.1 found them on: rad0012, rad0017, rad0021, rad0023, rad0032, rad0033, rad0042, rad0044, rad0046, rad0049, rad0051, rad0052, rad0053, rad0054, rad0107, rad0108, rad0110.

## Steps

1. Disposition (this item, done 2026-12-19): table in Detailed Solution. Corrections: rad0024 and kernelcommon/ are added; rad0023/rad0042 go via RUM53 A; rad0110 is in no recipe; rad0053/rad0054 are archive candidates (no shipped config reaches them).
2. Baseline count: with `PYTHONPATH=tools python3 -m bigcherry --engine radiance pin-triage <next ref> --json`, count the patch ids anchored under libr4d/, libgeneric/ and kernelcommon/ (2026-12-19 against v2.10.1: 18 with rad0024). Record the count in Notes.
3. C1 rad0110: move libr3d-bc/bc_i8a8_multi_wide.h to a shared owned header directory (both libraries include it; one text). libr4d-bc gets the generated i8a8 unit (gfx1201 pass only) and the gemm_iq8r_multi_m16_bc row. Archive rad0110 and drop its unit-sharing.toml entry. Check whether bc_8a8_host.cpp's extracted helpers can then call the included unit's own (would retire the r4d_8a8_host_helpers origin; verify symbol visibility first).
4. C2 rad0107+rad0108: add the native block, run harness build on both architectures, archive both. Drop the unit-sharing entry.
5. C3 rad0012: shim header, helper_config.cpp in libr4d-bc and libr2d-bc, helper lookup order, exports.map; update helper_plugin_set_test / helper_plugin_config_test; archive.
6. C4 rad0046: confirm the launch-template tile parameter and the helper's row lookup (name vs op) first; owned row; archive. If the template lacks the parameter, record 'stays' with the reason.
7. C5 collectives: owned bc_ar_ts3.h, rows in both libraries with the ts_* axes, the libr3d-bc collective table test extended, a three-rank harness case added (gap below). Archive rad0032/rad0033 and decide rad0024. rad0017 and rad0021's derivation stay; record the reason in each package README.
8. C6a de-fork: narrow both impl headers to B16, restore upstream templates for every other layout, delete the digest check; the attention families show identical hashes for non-B16 layouts against pristine upstream and B16 hashes equal to the patched build.
9. C6b rows: owned B16 and E4M3 rows in libr4d-bc and libr3d-bc. rad0049/0051/0052 shrink to their arch and contract edits, or fold into rad0048/rad0050 (RUM53 step 3 consolidation). Decide rad0053/rad0054: archive if unreached.
10. After each cluster: recipes, unit-sharing.toml, ENHANCEMENTS.md and the patch catalogue updated in the same PR. No legacy names and no aliases: callers move to the new row and symbol names.
11. Close: rerun step 2 and report before and after in Notes.

## Detailed Solution & Technical Design

Inputs read 2026-12-19: every listed patch package, recipes.toml, unit-sharing.toml, the configs, the libr4d-bc / libr3d-bc / libr2d-bc components, shim/, rewrite/r3_rewrite.py, archs.yaml, and pin-triage v2.10.1 --json (patch_anchors, repair, drift).

### List check (corrections)

The 17 ids are right for files under libr4d/ and libgeneric/. Three corrections:
- kernelcommon/ is a shared kernel header directory that every library's collective entry includes. rad0024 edits only kernelcommon/rad_ar_entry.h, so it is missing from the list. rad0017, rad0021, rad0032 and rad0033 edit that header as well. rad0051 also edits kernelcommon/rad_gpu_shapes.h. The before and after counts in the acceptance criteria use libr4d/ + libgeneric/ + kernelcommon/.
- rad0110 is in no recipe (state untested): no build composes it, so it costs a rebase check but nothing ships.
- rad0023 and rad0042 leave by RUM53 addition A (archive), not by a move.

### Key findings

1. The owned libraries compile the composed (patched) libr4d source. libr3d-bc copies {engine_source}/libr4d into its build tree (r3_rewrite.py) and builds the attention, collective, gdn, moe and i8a8 units from that copy. libr3d-bc's attention units require rad0051's BC_LIBR3_NATIVE / O_R3NATIVE code (shim/bc_attn_native.h names rad0051 as owner). A move therefore has to give both libr4d-bc and libr3d-bc the change before the patch can go. Removing a patch changes the gfx1100 build too.
2. rad0051 is a fork. Its two 750-line section replacements swap upstream's whole r4d_attn_prefill_kernel template and r4d_attn_decode_body for our extracted copies, bc_b16_prefill_impl.h (895 lines) and bc_b16_decode_impl.h (783 lines). Those copies serve every KV layout, not just B16. Upstream changes to those templates (v2.10.1: prefill file +185 lines, decode file +230) therefore reach no layout, fp8 and bf16 included. rad0051 also keeps a sha256 identity check on the two headers in patch.py, which the no-fingerprint rule forbids. Ending the fork is the largest item in this plan.
3. A --tune-pin key that a kernel does not offer is a hard error for every kernel serving the op (core/plugin/select.cpp at the pin: 'RADIANCE_TUNE asks ... which kernel ... does not offer'). The TP3 configs pin all_reduce:ts_pieces,ts_fuse,ts_once,ts_duplex. So every all_reduce row that the TP3 graph resolves, on every rank's library, must declare those axes. An owned collective row has to replace both three-rank host rows (oneshot and twoshot) in both libraries, or the pin fails at start.
4. Upstream v2.10.1 already has pieces at any world size in r4d_ar_twoshot_wide_exact_body<T,LANES,WS,PIECED,FORM,CHAIN>, the launch takes a shard_weights argument, and duplex weights exist at four ranks. Only ts_fuse (one loop sends piece j+1 and assembles piece j) and ts_once (write the reduced shard once) change the kernel body. Pieces and duplex weights become launch arguments of upstream's own ar_twoshot_launch<3>.
5. libr4d-bc already has the target pattern twice. w4_gemv_row.hip includes the pristine r4d_moe.hip and hands back to its launcher. libr3d-bc's i8a8 wrapper includes r4d_gemm_i8a8.hip and then the owned bc_i8a8_multi_wide.h, which uses the unit's file-local kernels. rad0110's entry is that same header's text for libr4d, so it moves by reuse with no new kernel code.

### Mechanism: how an owned kernel registers and wins

Selection takes the first library in server.kernels (configs list libr4d-bc first; archs.yaml lists the helper's plugins with libr4d-bc / libr3d-bc / libr2d-bc ahead of the card's library) that has a row matching the op, constraints and band. Within a library the priority decides. An owned kernel therefore needs:
(a) A generated translation unit in the owned component's CMakeLists. It #includes the pristine upstream unit from {engine_source} (never a copy) and then an owned header that defines our kernel and our launcher. The header uses the unit's file-local templates and helpers. Device passes that must not see the unit are guarded with __HIP_DEVICE_COMPILE__ / __gfxNNNN__, as moe_unit.hip does.
(b) A row in the component's extra_rows.cpp (libr4d-bc) or *_rows.cpp (libr3d-bc). The row uses upstream's op name and schema, and constraints equal to the row it replaces or narrower. The name is either the upstream name (collectives: every rank must issue the same kernel names) or name_bc (all other rows). Priority is the replaced row's priority.
(c) Decline and hand back: when the owned launcher's own condition fails (axis at default, a form it does not serve), it calls the included upstream launcher, so the shared row serves every case.
(d) The upstream file stays pristine. The patch's edits to that file are deleted, and the package is moved unchanged to engines/radiance/patches/archive/ with an ARCHIVE.md naming the successor row and file. Recipes drop the id. unit-sharing.toml drops the layer.
(e) Where the change sits in the middle of an upstream kernel body and no argument or template parameter reaches it (rad0107/rad0108, the fused/once hop), there are two routes. One is a native block rule in the owned component's native/*.rw, applied to the build-tree copy as libr3d-bc already does. It touches no upstream library, but it is still one anchored block a bump re-checks. The other is to keep the patch and record why, as the owner rules allow where an extension cannot work. Each such case is named per cluster.

### Disposition table

| patch | changes (upstream files) | shipped configs/recipes that reach it | disposition |
|---|---|---|---|
| rad0110 | gemm_nt_q_multi entry + row at group 256 (r4d_gemm_i8a8.hip, r4d_rows.cpp, r4d_plugin.h) | no recipe; its gfx1100 twin is already libr3d-bc's gemm_iq8r_multi row (bc_i8a8_multi_wide.h) | MOVE (C1): libr4d-bc row over the included unit with the shared header; archive. If the gfx1201 harness shows a regression, archive with no row. |
| rad0107, rad0108 | gdn recurrent update: anchor bound read through readfirstlane, only in NORM&&CV variants (one line) | serving-core; Qwen 27B TP3 and Flash-Next gdn layers (gfx1100 spills) | MOVE (C2) to one libr3d-bc native block (gfx1100, where the spills are). gfx1201 is decided by resource records: if pristine gfx1201 has no added spills, libr4d stays pristine with no row. Otherwise libr4d-bc gets the same rewrite step (see e). Still present at v2.10.1 (line 302). |
| rad0012 | bc_helper_config.h created in libr4d/, implementation in r4d_rows.cpp, typed refusal trace in r4d_args.h | serving-core; every remote-MoE helper (the helper requires bc_r4d_configure_helper in the card's library) | MOVE (C3): header to shim/; libr4d-bc and libr2d-bc define it as libr3d-bc already does; the helper looks the symbol up in the first library of its plugin list that exports it. Loss: refusal_trace inside pristine libr4d rows falls back to upstream's own switch (open question). |
| rad0046 | restores had_quant_act_fp8 and moe_gemm_fp8a8 rows, 64-column fallback predicate (r4d_moe.hip, r4d_quant_act_fp8.hip, r4d_rows.cpp, r4d_plugin.h, r4d_shapes.cpp, layout, created r4d_moe_block_fp8_geometry.h) | serving-core; Flash-Next and gfx1201 helper | MOVE (C4): had_quant_act_fp8_bc already exists in libr4d-bc and libr3d-bc (registry.cpp 'Match rad0046 exactly'); add moe_gemm_fp8a8_bc in libr4d-bc's moe unit TU with an owned launcher that applies the width predicate and calls the unit's launch template. Not verified: whether the helper resolves these rows by exact name (SUMMARY says so) or by op; if by name, the helper's lookup moves to the _bc names in the same PR. |
| rad0021 | link-weighted three-rank two-shot shards (r4d_ar_entry.hip, r4d_ar_twoshot_Nrank_exact.hip, r4d.h, created bc_ar_lifecycle_impl.h, kernelcommon/rad_ar_entry.h) | serving-core; Qwen 27B TP3 (all prod TP3 configs) | SPLIT (C5): the launch half (weights passed to ar_twoshot_launch<3>) moves into the owned collective row; the weight derivation in the shared instance (kernelcommon) stays a patch until an upstream three-rank weight hook exists. |
| rad0024 (not in list) | three-rank one-shot runs the weighted two-shot from ts_min (kernelcommon/rad_ar_entry.h) | serving-core; TP3 | STAYS (kernelcommon dispatch inside the shared entry; same reason as rad0021's derivation) unless C5's owned oneshot row absorbs the dispatch, which it does when the owned row is the only three-rank oneshot. Decided in C5. |
| rad0032, rad0033 | ts_pieces / ts_pieces_min / ts_fuse / ts_duplex / ts_once axes on every all_reduce tunable table; fused and once hops in the kernel body (r4d_ar_twoshot_Nrank_exact.hip, r4d_args.h, r4d_rows.cpp, r4d.h, kernelcommon) | serving-core; all TP3 configs pin all four axes | MOVE (C5): owned three-rank host rows ar_oneshot_3rank_exact_host and ar_twoshot_3rank_exact_host (same names) in libr4d-bc (new) and libr3d-bc (existing table), with the axes; pieces and duplex through upstream's launcher; fused/once as an owned kernel template over upstream's device helpers (R4DArWidePeers, r4d_ar_wide.h, r4d_ar_shards.h). Two manual repairs at v2.10.1 go with it. |
| rad0017 | process-wide shared rendezvous (kernelcommon/rad_ar_entry.h, r4d_ar_entry.hip, r4d_ar_oneshot_2rank_exact.hip, created bc_ar_rendezvous_impl.h / bc_ar_lifecycle_impl.h, engine src) | serving-core; every mixed-card TP layout | STAYS: cross-library rendezvous that the engine exports and every library's entry includes; no extension point exists (needs an upstream rendezvous hook). One manual repair at v2.10.1 (n3-rendezvous-close). |
| rad0023 | one-shot all-reduce timeline (r4d_ar_oneshot_Nrank_exact.hip) | radiance-diag only | ARCHIVE via RUM53 A (see RUM53). |
| rad0042 | selftest cases for B16/V4 layouts (r4d_selftest.cpp, a host test) | radiance-vtp44-evidence only | ARCHIVE via RUM53 A. |
| rad0044 | route record/replay (libgeneric router, rows, shapes, plugin.h; arch moe block; 38 edits in 16 files) | radiance-vtp44-evidence only (diagnostic) | STAYS for now: a diagnostic, not a served kernel; the replay kernel is inside libgeneric's router unit, with no row seam. Recommend the same live-user test as RUM53 A (owner question). |
| rad0049 | E4M3 Flash-Next attention rows, arch admission (r4d_attn_paged_gqa8.hip, created bc_kv_rows.h, r4d_plugin.h, r4d_rows.cpp, arch/qwen4exp_fp8) | serving-core; all Flash-Next configs (kv fp8) | MOVE kernel/row half (C6b); arch admission STAYS (arch/ file, not a kernel library). |
| rad0051 | B16 stores/readers; replaces prefill and decode templates whole (fork); model_bf16, qk_norm_rope_gate, gqa8, shapes, kernelcommon/rad_gpu_shapes.h, arch, libref | serving-core; bf16_i8 is the standard KV (Qwen 27B TP3, flashnext-4gpu-bf16i8) and libr3d-bc's gfx11 attention units | DE-FORK then MOVE (C6a/C6b): see C6. Arch, libref and kernelcommon shape edits STAY with the KV contract (rad0048/rad0050). |
| rad0052 | Qwen4exp GQA6/page4 and Qwen35 GQA6/page16 B16 rows, DFlash2 isolation (attn_paged_* units, r4d.h, r4d_plugin.h, arch) | serving-core; Qwen 27B (bf16_i8) and Flash-Next bf16i8 config | MOVE rows (C6b); arch STAYS. |
| rad0053 | fp8_v4 and k6_v4 stores/readers/rows | serving-core; no shipped config selects fp8_v4 or k6_v4 (configs grep) | ARCHIVE candidate, not a move: no reachable row. Blocked by rad0054 and rad0042 requiring it (rad0042 leaves via RUM53 A); decide with rad0054. |
| rad0054 | E4M3 prefill precision modes off/QK/PV/both on Qwen35 H256/GQA6/page16 (attn_paged_h256_gqa6, rows, arch, tests; --attn-prefill-fp8 in the serving contract) | serving-core; no config sets --attn-prefill-fp8; qwen27b-tp3-long-q8-fp8 uses the fp8 cache with mode off | ARCHIVE candidate after checking that mode off needs none of its rows (unverified). If the fp8 config needs its rows, MOVE rows in C6b. |

### Cluster order (smallest first; each is one PR, proved by the unit harness, patch archived in the same PR)

C1 rad0110 -> C2 rad0107+0108 -> C3 rad0012 -> C4 rad0046 -> C5 three-rank collectives (rad0032+0033, launch half of rad0021, maybe rad0024) -> C6a KV de-fork (rad0051's impl headers narrowed to B16 layouts, upstream templates restored for every other layout) -> C6b KV rows to the owned libraries (rad0049/0051/0052 kernel halves), with rad0053/0054 archived or moved by the reachability decision. Run C1 to C4 in parallel slices (independent units); C5 and C6 each need one integration owner. None of this holds the RUM53 bump. C5 and C6a remove manual repairs (rad0032, rad0033, both rad0051 hooks), so if they are ready first they shorten the bump. Otherwise RUM53 repairs those anchors (with the RUM53 B merges) and this plan moves them after.

### Where upstream code stays patched (rules allow it where an extension cannot work)

- rad0017 rendezvous and the shared three-rank weight derivation in kernelcommon/rad_ar_entry.h (rad0021, rad0024): the instance is shared by every library and has no hook.
- rad0049/0051/0052 arch and runtime-contract edits, which belong with rad0048/rad0050 (KV ABI), not with a kernel library.
- rad0107/0108 on gfx1201, only if the resource records show the gfx1201 variants spill on pristine source (then the block rule in an owned build, not an edit to libr4d.so's source).

## Code Samples & Guidance

### M0 Generated TU (CMake, owned component); the pattern already used for moe_unit.hip and libr3d-bc's i8a8 wrapper

```cmake
# libr4d-bc/CMakeLists.txt
set(i8a8_unit ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
file(GENERATE OUTPUT ${i8a8_unit} CONTENT
  "#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1201__)\n#include <r4d_gemm_i8a8.hip>\n#include \"bc_i8a8_multi_wide.h\"\n#endif\n")
set_source_files_properties(${i8a8_unit} PROPERTIES COMPILE_OPTIONS "${i8a8_flags}")  # flags read from libr4d's unit list (r3_read_unit_lines), as for r4d_moe
# add ${i8a8_unit} to HIP_SOURCES; INCLUDES gains the shared owned header dir
```

### M1 Row with decline and hand-back (extra_rows.cpp)

```cpp
extern "C" int bc_rad_gemm_iq8r_multi(const RadArgs*, RadStream);   // owned header, included after the unit
static const RadConstraint kIq8rMulti[] = { RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CDIV("K", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"), RAD_CLE("M", 16) };
// same op, schema, layout hooks and priority as libr3d-bc's gemm_iq8r_multi row (one row table text, both libraries)
row("gemm_iq8r_multi_m16_bc", "gemm_nt_q_multi", ..., R4D_PRIO_GEMM_I8_M16 + 1, kIq8rMulti, bc_rad_gemm_iq8r_multi,
    /*layout*/ r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, nullptr, r4d_rad_unrelayout_i8_multi);
```

General launcher shape for a row that replaces an upstream row of the same op:
```cpp
int bc_launch(const RadArgs* a, RadStream s) {
  if (!owned_condition(a)) return upstream_file_local_launch(a, s);   // visible: the unit is included above
  return owned_kernel_launch(a, s);
}
```

### C2 gdn bound (libr3d-bc/native/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip.rw); one block, same text rad0108 leaves

```
# find (upstream v2.10.1 line 302)
  if (ANC && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;
# replace
  if (ANC && !(NORM && CV) && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;
  if (ANC && NORM && CV) { const int nacc_u = __builtin_amdgcn_readfirstlane(nacc); const int T_u = __builtin_amdgcn_readfirstlane(T);
    if ((T_u > 0 && T_u > RU_TMAX) || nacc_u < 0 || nacc_u > RU_TMAX) return; }
```
The s09_gdn_rec wrapper already includes ../r4d-src/<unit>.hip, so the block applies through the existing rewrite step.

### C3 helper config

```text
git mv (content) libr4d/bc_helper_config.h text (from rad0012 patch.py HELPER_CONFIG_H) -> engines/radiance/shim/bc_helper_config.h
libr4d-bc: add helper_config.cpp (same 6 lines as libr3d-bc/helper_config.cpp); exports.map gains bc_r4d_configure_helper, bc_r4d_helper_config
libr2d-bc: same
moe-remote helper (worker_plugin_config.h): configure = first plugin in arch.plugins that exports bc_r4d_configure_helper
    (today: the card's own library, last); refuse when none exports it (existing message)
libr3d-bc r3_moe_settings.h: include from shim, not from the composed libr4d dir
delete the weak-symbol branch from r4d_args.h (pristine): upstream r4d_trace_on serves libr4d rows
```

### C4 moe_gemm_fp8a8

```cpp
// libr4d-bc units/moe_unit.hip already includes r4d_moe.hip for gfx1201; add after it:
#include "bc_moe_fp8a8_row.h"   // owned: width predicate (text of rad0046's r4d_moe_block_fp8_geometry.h, now an owned header) + launcher
int bc_moe_gemm_fp8a8(const RadArgs* a, RadStream s) {
  const int tile = bc_fp8_all_classes_aligned(a, 128) ? 128 : 64;   // the retained rule, no new bound
  return r4d_moe_fp8a8_launch_tile(a, s, tile);                     // UNVERIFIED: upstream's launch template must take the tile width; if it does not, C4 keeps rad0046's r4d_moe.hip edit as a native block
}
```

### C5 three-rank collectives

```cpp
// libr4d-bc: units/ar_ts3.hip = #include <r4d_ar_entry.hip>, <r4d_ar_oneshot_Nrank_exact.hip>, <r4d_ar_twoshot_Nrank_exact.hip>, then "bc_ar_ts3.h"
// libr3d-bc: the existing collective wrappers include bc_ar_ts3.h after r4d_ar_twoshot_Nrank_exact
static const RadTunable tArTs3[] = { /* upstream tAr axes, spelled from ar_tunables.h */,
  {"ts_pieces",...,1}, {"ts_pieces_min",...,0}, {"ts_fuse",...,0}, {"ts_duplex",...,0}, {"ts_once",...,0}, {"ts_min",...} };
int bc_ar_twoshot3(const RadArgs* a, RadStream s) {
  const Ts3 t = ts3_axes(a);                       // from the row's resolved tunables
  const int* w = t.duplex ? duplex_weights(inst) : settled_weights(inst);
  if (!t.fuse && !t.once)                           // pieces and duplex need no kernel change
    return ar_twoshot_launch<3>(..., w, t.pieces_for(numel), /*timeline*/0, R4D_AR8_FORM_LOCKSTEP);
  return bc_ar_ts3_fused_launch(..., w, t);        // owned kernel: R4DArWidePeers / r4d_ar_wide.h flags / r4d_ar_shards.h; our hop loop only
}
// rows: ar_oneshot_3rank_exact_host and ar_twoshot_3rank_exact_host (upstream names and constraints, field for field as collectives_rows.cpp
// already does), tunables tArTs3. Every all_reduce row the TP3 graph resolves then offers ts_*, so the configs' --tune-pin stays legal.
```
Delete from libr3d-bc: nothing upstream; add the two rows to collectives_rows.cpp with tArTs3 and extend test_collective_rows_in_libr3d_bc.py.

### C6a KV de-fork (the RUM53 B merged hook, made the long-term form)

```cpp
// upstream template stays; our template is a different name, instantiated only for B16 layouts
template<int NWARPS,int TILE,int HEAD_DIM,int GQA,int BS,int KVP,int OPT,int WIN,RadKVLayout L>
__global__ void bc_b16_attn_prefill_kernel(const R4DArgs a);   // bc_b16_prefill_impl.h narrowed: static_assert(r4d_b16_layout(L))
// owned rows attn_prefill_h256_gqa6_b16i8_bc etc. launch bc_b16_*; every non-B16 layout resolves upstream's row (pristine template)
```
V4/K6/I4R/R3N branches leave the owned header: I4R and I6R are upstream (2.4.0). V4/K6 go with rad0053's archive decision. R3N (gfx11 native) stays with libr3d-bc's bc_attn_native.h, or upstream's gfx11 path if it serves at parity (prove with the attn_prefill_i8 / attn_decode_i8 families). Remove the sha256 _verified_owned_source check.

## Files

Read/changed by the clusters (repo-relative):
- engines/radiance/recipes.toml; engines/radiance/patches/unit-sharing.toml; engines/radiance/patches/archive/<id>/ + ARCHIVE.md
- engines/radiance/components/libr4d-bc/{CMakeLists.txt, extra_rows.cpp, exports.map, origins.toml, README.md, new helper_config.cpp, new bc_moe_fp8a8_row.h, new units via file(GENERATE)}
- engines/radiance/components/libr3d-bc/{CMakeLists.txt, collectives_rows.cpp, ar_tunables.h, i8a8_rows.cpp, bc_i8a8_multi_wide.h (moves to shared dir), helper_config.cpp, r3_moe_settings.h, native/<gdn unit>.hip.rw (new), attn_prefill_rows.cpp, kv_store_rows.cpp, README.md}
- engines/radiance/components/libr2d-bc/{CMakeLists.txt, helper_config.cpp (new)}
- engines/radiance/components/moe-remote/{worker_plugin_config.h, helper_plugin_set_test.cpp, helper_plugin_config_test.cpp}
- engines/radiance/shim/{bc_helper_config.h (new), bc_attn_native.h}
- engines/radiance/patches/{rad0012,rad0021,rad0024,rad0032,rad0033,rad0046,rad0049,rad0051,rad0052,rad0053,rad0054,rad0107,rad0108,rad0110}_*/
- tools/lab/radiance/unit_families.toml (new families: ar_ts3 three-rank, moe_fp8a8, attn_b16 prefill/decode)
- tools/tests/release/{test_collective_rows_in_libr3d_bc.py, test_helper_config_exports_in_libr3d_bc.py, run_libr4d_bc_built_plugin_tests.py}
- docs/reference/engines/radiance/ENHANCEMENTS.md

## Validation

Per cluster, card-free first (canary), then the card stages only for the rows a shipped config reaches:
- `PYTHONPATH=tools python3 tools/lab/radiance/unit_harness.py build --family <f> --arch gfx1201` and the gfx1100 path (bc_plugin_ab.py through the harness): resource records show no added spill, private segment or LDS growth against the release. Families: C1 iq8r; C2 gdn_state; C4 moe_w4a8i8 plus a new moe_fp8a8 overlay; C6 attn_prefill_i8, attn_decode_i8, kv_transfer and new attn_b16.
- `unit_harness.py run --family <f> --arch <a>` (takes the gpu lease itself; short windows): hash identical to the patched build, replay not slower beyond the medians' spread (reject only regressions), selftest clean.
- Selection: the built-plugin tests (libr4d_bc_built_plugin_tests, libr3d-bc row tests) show the owned row present, and a config dry resolve (`bc-model` plan on qwen27b-tp3-long-q8 and flashnext-4gpu) shows the owned row winning the band.
- Gap, not verified: no harness family covers three-rank collectives. C5 needs a three-process case (the engine selftest's all-reduce cases at world 3, host-staged) giving bit-identity of the reduced output for each ts_* setting before any card run.
- Composition: `PYTHONPATH=tools python3 -m bigcherry --engine radiance patch-rebase-check --all` and the components-build / component-tests lane steps pass with the archived ids removed from recipes.
- Release: Gate E on the release that carries each cluster.

2026-12-19 card-free evidence for this pass: the fenced rad0051 passes compose `--compile syntax` for both archs at the pin, applies once and lexes at v2.10.1. The gdn_state gfx1201 build without rad0107/0108 shows 20 changed kernels (spills 130 to 154). Greps showed no fp8a8 consumer and that wfmt_rows.cpp references the rad0046 symbol. The loader code shows device filtering is per plugin.

## Effort & Risk

C1 S, C2 S, C3 S-M, C4 M (blocked on two unverified facts), C5 L (cross-library rows, tune-pin contract, harness gap), C6 L (1,678-line fork, gfx11 native branch, four dependent patches). Risks: (1) the tune-pin hard error at start if any resolved all_reduce row lacks the ts_* axes; (2) removing a patch also changes libr3d-bc's gfx1100 units, because that build copies the composed libr4d; (3) rad0051's de-fork may expose fp8/bf16 behaviour changes upstream made since 2.2 that our fork hid. That is the point, but it needs the attention hash and replay on both architectures before release; (4) C2 moves an anchored edit into an anchored native block: libr4d is pristine, but the block is still re-checked at a bump.

## Standards



## Acceptance Criteria

Every listed patch (plus rad0024) has a recorded disposition. The moved ones are moved and archived with no regression in the unit harness (resources, hash, replay). The patch ids anchored under libr4d/, libgeneric/ and kernelcommon/ at the next triage are reported before (18 at v2.10.1) and after. Each patch that stays records its reason in its README.

## Notes

2026-12-19: created from the owner-approved bump-complexity review. Does not hold the bump (RUM53). The list is from triage anchors; how many can move has not been checked.

2026-12-19 detailed: disposition table, mechanism and clusters C1 to C6 (Detailed Solution). Baseline: 18 patch ids anchored under libr4d/, libgeneric/ and kernelcommon/ at v2.10.1 (the listed 17 plus rad0024). Expected after the plan: rad0017 and rad0044 stay; rad0021 and rad0024 shrink to kernelcommon; the arch halves of rad0049/0051/0052 move to the KV contract. Not verified: the moe fp8a8 launch template's tile parameter and how the helper looks up rows (by name or by op) (C4); whether gfx1201 gdn variants spill on pristine source (C2); whether mode off of the fp8 config needs rad0054's rows; no three-rank collective harness case exists (C5). Open for the owner: refusal_trace in pristine libr4d rows after C3 (accept upstream's own switch?); archive rad0044 by the RUM53 A test; archive rad0053/rad0054 (no shipped config reaches them).

2026-12-19 owner-approved: the KV step (cluster C6) also retires the fp8_v4 and k6_v4 formats and the E4M3 prefill mode. First move the base E4M3 (kv-cache-dtype fp8) paged attention launchers that rad0054 supplies into our own library; then archive rad0054 and rad0053 and remove the attn_prefill_fp8 serving setting and the matching owned prefill rows. Prove the fp8 rows with the unit harness before archiving: the release config qwen27b-tp3-long-q8-fp8 depends on them.

2026-12-19 (implementation pass). Still needs a card: (1) S4 gfx1100 fp8 attention, shim against native; (2) S7 collective case run; (3) S8 de-fork numerics. Owner decision only if (1) regresses: either a small core patch adding a `device.arch` constraint fact, so libr4d-bc rows can name gfx1201 (upstream-owned code, used where an extension cannot work), or keep libr3d-bc's native fp8 rows ahead by also building a gfx11 path for them in libr4d-bc through libr3d-bc's rewritten tree (a cross-component build dependency). The trial file list for S5: serving.toml, native_fleet_config.cpp and its test, native_tuning_fields.h, gen_fixture_presets.py, session_fake_engine.cpp, serving_test.cpp, stored_manifest_cache.cpp and its test, serving README, serving-manifest.v3.schema.json, serving-fields.md, serving-settings-inventory.toml, naming-exceptions.toml, unit-sharing.toml, model_constant_guard.toml, radiance_lab_records.py, test_attn_prefill_in_libr3d_bc.py, test_radiance_kv_row_helper.py, test_radiance_rad0053_54.py (moves to the archive).

2026-12-19 owner-approved: merge rad0107 and rad0108 into one patch whose name and summary say it keeps the gdn recurrent update from spilling, with one test and one measurement. Both stay as a patch (composed source must be identical before and after the merge).

2026-12-20 ordered step added after S8: S9, move the bf16_i8 (B16) store, prefill and decode kernels of rad0051/rad0052 into the owned libraries (the kernel half of C6b), so rad0051 keeps only the engine's knowledge of the format (arch, shapes, reference, tests). Accept: identical store bytes and attention output hashes against the patched build on gfx1201 (R9700) and gfx1100 (XTX) with the unit harness (card needed); composition and syntax clean.

2026-12-20 owner decision: keep bf16_i8 as the standard KV; upstream libr4d dropped the fp8 paged-attention rows for head 256 GQA 6/12 in v2.0.0, so fp8 users move to i8 and fp8 is retired. This replaces S4 and S5 and the fp8 half of the KV move; S9 (bf16_i8 kernels to the owned libraries) stays. Ordered replacement: F1 i8 canary on gfx1100 and gfx1201 and the i8 / fp8 / bf16_i8 Flash-Next measurement; F2 move the fp8 configs to i8 and retire the 27B fp8 variant; F3 archive rad0054 and rad0053, delete the fp8 rows in the owned libraries and the fp8-only serving settings; F4 split what rad0051 needs out of rad0049 (rad0051 requires rad0049) and archive the rest of rad0049. F3 and F4 only after F2.

2026-12-20 i8 canary: the four-card Flash-Next set (engine on gfx1201) starts and answers with kv-cache-dtype i8. A gfx1100 engine does not start: attn_paged_gate_quant has only fp8_e4m3 there, in every shipped library list. So the XTX tensor-parallel configurations stay on fp8, and F3 (deleting fp8 rows) keeps the gfx1100 gated attention rows until a gfx1100 i8 kernel exists. The i8 switch of the other configurations ships after a quality and speed comparison with fp8.

XTX int8 card check (two-card Flash-Next, build of 6fafd6429, one start each, no gfx1030 helper): int8 starts and answers like the bf16 control; decode 21.4-21.6 ms/step against 21.9-22.4; draft acceptance 75.2% against 73.0%; 64-67k cold prefill no slower. No KLD: plain KLD cannot rank KV caches on this model. bf16_i8 does not start on gfx11 (no paged attention or kv_store kernel for it). The fp8 XTX Flash-Next configurations therefore use int8. Separate open fault: the shipped tp2 XTX configuration with its gfx1030 helper fails to start in every cache type (12 MB VRAM shortfall on the helper).

F3: rad0053 and rad0054 are archived with the attn_prefill_fp8 serving setting and libr3d-bc's gqa6 fp8 prefill (four) and decode rows. Built plugin: 201 tests pass, no common kernel differs from the reference. Still to do (F4): the gqa12 and h128 gqa4 fp8 rows, which come from rad0049, rad0051 and rad0052.

## Ordered slices (2026-12-19)

1. **S1, rad0051 fence and digest removal** (basic). The diff above, plus deleting `_PREFILL_SECTION` and `_DECODE_SECTION`. Accept: `patch-compose-check --source radiance --compile syntax --arch gfx1201,gfx1100` passes, the rad0051 package tests pass, and patch-lint passes. No card.
2. **S2, rad0110 archive** (basic). Move unchanged and add the ARCHIVE.md row. Accept: compose-check passes and no recipe references it. No card.
3. **S3, rad0046 off the libr3d-bc path, then archive** (intermediate). Add libr3d-bc had_quant_act_fp8.hip, switch wfmt_rows.cpp, archive rad0046, update naming-exceptions.toml and unit-sharing.toml, and update test_wfmt_rows_in_libr3d_bc.py. Accept: compose-check passes, release tests pass, the dropped-row list and restore point are in ARCHIVE.md, and the gfx1100 had_quant device code is unchanged (objdump diff on scratch copies). No card.
4. **S4, C6a fp8 base rows into libr4d-bc** (advanced). Add the header, unit, rows, the `tAttnSplit` move, the libr3d-bc fp8kv row deletion, the new release test and the `attn_fp8` harness family. Accept: card-free `unit_harness.py build --family attn_fp8 --arch gfx1201` shows 0 changed kernels against the rad0054 build. **Card (gpu1 or gpu0, short window):** `unit_harness.py measure --family attn_fp8 --arch gfx1100`, libr4d-bc shim against libr3d-bc native. No regression means ship; a regression goes to the owner decision in the notes.
5. **S5, C6b archive rad0054 and rad0053, remove attn_prefill_fp8** (intermediate). Reapply the trial's file list (notes) and delete fp8_v4/k6_v4. Accept: patch-lint, the patch/release/core tests and compose-check pass, and the fp8 config still resolves its attention rows to libr4d-bc (`bigcherry --engine radiance` row-resolution dry run, card-free).
6. **S6, rad0012 helper config into libr4d-bc** (intermediate). Add the shared impl header, include it from both libraries, update exports.map, and grep `refusal_trace` consumers to decide on the r4d_args.h trace edit. Accept: helper_plugin_set_test ("exports bc_r4d_configure_helper") passes with libr4d-bc. No card.
7. **S7, three-rank collective harness case** (advanced). Add collective_case.cpp, the `driver` key and the `ar3` family. Accept: it builds card-free. **Card (one card):** the case runs bit-exact with and without rad0032.
8. **S8, C6c de-fork rad0051** (advanced), after S5. Per C5. The harness families attn_prefill_i8 and attn_decode_i8 run on gfx1201 and gfx1100 (card).

## Implementation detail, 2026-12-19 (supersedes the C6 text above where they differ)

Card-free checks run for this pass (throwaway worktree from origin/main, scratch deleted afterwards):

- **rad0051 fence works at both revisions.** The fenced rad0051 (code below) passes `patch-compose-check --source radiance --compile syntax --arch gfx1201,gfx1100` at the current pin (every libr4d, libr3d-bc and libr4d-bc unit, host and device passes), and the full `--compile none` composition passes. Applied to the v2.10.1 prefill and decode files, both fence pairs land once; the fenced regions (797 and 807 lines) lex cleanly under `clang++ -E` (balanced `#if 0`/`#endif`, no unterminated literals). The v2.10.1 repair is therefore the fence, not a wider span limit.
- **rad0107/rad0108 are still needed on gfx1201.** `unit_harness.py build --family gdn_state --arch gfx1201` without both patches changes 20 kernels against the patched reference: VGPR spills go up on 16 kernels (130 to 154 in total), and 4 kernels gain 2 VGPRs. Neither the bound nor the fused-norm path is upstream at v2.10.1. Both edit lines inside the upstream template, so no extension point exists. They stay as patches (the owner rule allows patching upstream-owned code where an extension cannot work).
- **rad0046 has one live consumer, and it is not the GEMM.** No component, config, helper profile or tool selects `moe_gemm_q` with dtype `fp8a8`: moe-remote selects `moe_gemm_q` with the W4/int8 dtypes, and libr2d-bc already documents dropping fp8a8. The `fp8-wide-tile-all-classes` edit (the tile parameter) only changes the `W4=0, I8=false` instantiation, which is that fp8a8 row, so it goes away with the row. v2.10.1 still has upstream's plain `wide_n` at r4d_moe.hip:4099. The live consumer is `had_quant_act_fp8`: moe-remote calls `select_row("had_quant_act_fp8", aq)` (moe_remote_gpu.h:1354). libr4d-bc already serves it from its own wrapper (`r4d_quant_act_fp8_bc`). libr3d-bc/wfmt_rows.cpp still points at `r4d_rad_had_quant_act_fp8`, a symbol that only rad0046 adds, so that one launcher must switch before rad0046 can be archived.
- **C6 arch scoping.** Selection filters device rows per plugin code object (`Registry::row_runs_on_device` calls `plugin_runs_on_device`), and the only device fact is `device.p2p`. A libr4d-bc row therefore serves every card the plugin has code for. libr4d-bc is built for gfx1100 and gfx1201 and listed first in the TP3 configs, so a libr4d-bc fp8 row also wins on the gfx1100 ranks. Building the unit gfx1201-only (the moe_unit trick) is not safe here: the moe rows are reached only through the helper, which loads libr3d-bc on gfx1100, while attention goes through the serving `--kernels` list. Decision taken in this plan: libr4d-bc builds the fp8 attention unit for **both** archs through the shim headers (precedent: `had_quant_act_fp8_bc`), and libr3d-bc's two fp8kv rows are deleted (they would be unreachable). On gfx1100 this drops libr3d-bc's native `.rw` instantiation choice for the fp8 cache only. Its own header notes that no gain was ever measured for it, but a card check is still required (below). If it shows a regression, the fallback needs an owner decision (see notes).

### C6, corrected order

1. **C6a: base fp8 rows into libr4d-bc.** Add the owned header `bc_attn_h256_fp8.h`: rad0054's two launchers, renamed `bc_rad_attn_{prefill,decode}_h256_fp8`, hidden visibility. They use the unit's file-static helpers, so they are compiled in the same TU. Add a generated unit `units/attn_h256_fp8.hip` with the shim includes under `__gfx1100__`, then `<r4d_attn_paged_h256_gqa6.hip>`, then the header. Add the two rows to registry.cpp with rad0054's constraints, priorities, scratch hooks, capability and `tAttnSplit`. Delete `attn_{prefill,decode}_h256_gqa6_fp8kv_bc` from libr3d-bc. While rad0054 is still composed, upstream's unit already contains `r4d_rad_attn_*_h256_fp8`. The owned names carry the `bc_` prefix, so there is no clash. The gfx1201 code is the same source, so the harness build comparison must show 0 changed kernels.
2. **C6b: archive rad0054 and rad0053, remove the E4M3 prefill mode.** Move both packages unchanged to `patches/archive/`, add ARCHIVE.md rows, and move the package tests into `archive/<id>/tests/`. Delete the serving field `attn_prefill_fp8` and libr3d-bc's `_fp8_qk8_bc`, `_fp8_pv8_bc` and `_fp8_qk8pv8_bc` rows, using the file list of the trial that passed (notes). Configs drop `prefill_fp8`. Also delete fp8_v4/k6_v4 (#3222).
3. **C6c: de-fork rad0051** (B16 into our library) after C6b, per C5 of the original plan. With rad0053 gone, the owned template only has to serve B16 and I8.

### Other clusters, as implementable now

- **C1: rad0110.** Archive. It is untested, in no recipe, and duplicates libr3d-bc's `bc_i8a8_multi_wide.h`.
- **C2: rad0046.** (i) Switch libr3d-bc/wfmt_rows.cpp to a hidden wrapper `bc_r3_had_quant_act_fp8` in a new `had_quant_act_fp8.hip` beside the unit it already builds, exactly as libr4d-bc does. (ii) Archive rad0046. The dropped rows are `moe_gemm_fp8a8` (op `moe_gemm_q`, dtype fp8a8) with `r4d_moe_block_fp8_geometry.h`, `r4d_rad_layout_moe_fp8`, `r4d_rad_layout_fp8_rowmajor` and `r4d_shape_moe_gemm_q`, plus upstream libr4d's own `had_quant_act_fp8`. The restore point is the archive folder. Remove its naming-exceptions entry and its `r4d_moe` unit-sharing layer.
- **C3: rad0012.** Move the helper-config ABI into libr4d-bc: copy our own libr3d-bc/helper_config.cpp body (it is our code, not upstream's) into a shared component header `components/common/bc_helper_config_impl.h`, included by both libr3d-bc and libr4d-bc. Export `bc_r4d_configure_helper` and `bc_r4d_helper_config` from libr4d-bc's exports.map. The `r4d_args.h` trace branch stays a patch until its consumer is found (a grep of `refusal_trace` is in step S5).
- **C4: collectives (rad0032/0033 merged, RUM53 B1)** stay as one patch until the three-rank harness case exists. That case is designed in code below.
- **C5: rad0107/0108** stay as patches (see above).

## Implementation code, 2026-12-19

### S1: rad0051 fence (checked: compose and syntax pass at the pin; applies and lexes at v2.10.1)

```diff
--- a/engines/radiance/patches/rad0051_b16_kv_kernels/patch.py
+++ b/engines/radiance/patches/rad0051_b16_kv_kernels/patch.py
-import hashlib
@@
-def _verified_owned_source(filename: str, digest: str) -> str:
-    data = Path(__file__).with_name(filename).read_bytes()
-    if hashlib.sha256(data).hexdigest() != digest:
-        raise ValueError(f"rad0051 owned source identity mismatch: {filename}")
-    return data.decode("utf-8")
+def _owned_source(filename: str) -> str:
+    """An owned header of this package, read as it stands."""
+    return Path(__file__).with_name(filename).read_text(encoding="utf-8")
-_B16_PREFILL_IMPL = _verified_owned_source("bc_b16_prefill_impl.h", "2607dc9e...")
-_B16_DECODE_IMPL = _verified_owned_source("bc_b16_decode_impl.h", "00378f0e...")
+_B16_PREFILL_IMPL = _owned_source("bc_b16_prefill_impl.h")
+_B16_DECODE_IMPL = _owned_source("bc_b16_decode_impl.h")
@@  (delete _PREFILL_SECTION and _DECODE_SECTION; they become unused)
+_PREFILL_SIG = (r"^template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT, int WIN = 0>\n"
+                r"__global__ __launch_bounds__\(NWARPS \* 32\)[^\n]*\n"   # v2.10.1 adds amdgpu_waves_per_eu here
+                r"void r4d_attn_prefill_kernel\(const R4DArgs a\)\n")
+_DECODE_SIG = (r"^template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,\n"
+               r"         int WIN = 0>\n__device__ __forceinline__\n"
+               r"void r4d_attn_decode_body\(const R4DArgs& a, int splits\)\n")
+_DECODE_NEXT = r"^// Vectorised merge, used by the h256 launcher"
+
+def _fence(path, sig, next_def, header, tag) -> FilePatch:
+    begin = f"#if 0 /* BC_B16_UPSTREAM_TEMPLATE_BEGIN (rad0051 {tag}) */\n"
+    end = f"#endif /* BC_B16_UPSTREAM_TEMPLATE_END (rad0051 {tag}) */\n#include \"{header}\"\n"
+    return FilePatch(path=path, language="none", edits=(
+        Edit(id=f"b16-{tag}-fence-begin", anchor=sig, mode="insert_before", text=begin,
+             guard=re.escape(begin.strip()), expect_matches=1, max_span_lines=sig.count(r"\n") + 1,
+             rationale="fence the upstream template's first lines; the template text stays, compiled out"),
+        Edit(id=f"b16-{tag}-fence-end", anchor=(next_def if next_def else r"\Z"),
+             mode="insert_before" if next_def else "insert_after",
+             text=end if next_def else "\n" + end,
+             guard=re.escape(f'#include "{header}"'), expect_matches=1, max_span_lines=1,
+             rationale="close the fence before upstream's next definition (prefill: end of file)"),
+    ))
@@ PATCHES += (
-    FilePatch(path="libr4d/r4d_attn_prefill_h256_gqa6.hip", ... b16-prefill-typed-hook ... max_span_lines=750),
-    FilePatch(path="libr4d/r4d_attn_decode_h256_gqa6.hip", ... b16-decode-typed-hook ... max_span_lines=750),
+    _fence("libr4d/r4d_attn_prefill_h256_gqa6.hip", _PREFILL_SIG, None, "bc_b16_prefill_impl.h", "prefill"),
+    _fence("libr4d/r4d_attn_decode_h256_gqa6.hip", _DECODE_SIG, _DECODE_NEXT, "bc_b16_decode_impl.h", "decode"),
```

At the pin the prefill template runs to end of file. At v2.10.1 it also runs to end of file (line 945). The decode body ends at the `// Vectorised merge` comment at both revisions. Leaving the upstream text in place and compiled out means upstream changes to it can no longer break the anchor.

### C6a: libr4d-bc fp8 base rows

`engines/radiance/components/libr4d-bc/bc_attn_h256_fp8.h` (new; included after the pristine unit, so it uses the unit's file-static helpers):

```cpp
// The base E4M3 (kv-cache-dtype fp8) paged attention for head_dim 256, GQA 6, 16-slot pages: the unit's own
// prefill and decode paths over a one-byte E4M3 cache (KVP 0 without V4). Included after r4d_attn_paged_h256_gqa6.hip.
#pragma once
namespace bc_attn_h256_fp8 {
inline int fill(const RadArgs* a, R4DArgs* r) {
    if (check_dims_once() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* cache = r4d_opt(a, AP_KV);
    if (!cache || cache->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    return fill_paged_row(a, r, A_HEAD_DIM, 512);   // the 8-bit row stride, as the int8 cache
}
}  // namespace bc_attn_h256_fp8

extern "C" __attribute__((visibility("hidden")))
int bc_rad_attn_prefill_h256_fp8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = bc_attn_h256_fp8::fill(a, &r);
    if (rc != RAD_OK) return rc;
    r.splits = prefill_splits(a, &r);
    return prefill_launch<0>(&r, (hipStream_t)s);
}

extern "C" __attribute__((visibility("hidden")))
int bc_rad_attn_decode_h256_fp8(const RadArgs* a, RadStream s) {
    if (check_dims_once() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* cache = r4d_opt(a, AP_KV);
    if (!cache || cache->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    R4DArgs r;
    const int rc = decode_common(a, &r, A_HEAD_DIM, 0);
    if (rc != RAD_OK) return rc;
    return decode_launch<0>(&r, (hipStream_t)s);
}
```

When implementing, take the exact prefill fill sequence from rad0054's `h256_fill_byte_prefill<RAD_KVQ_NONE>`, which is archived unchanged in C6b. Copy it as `fill` without its Layout template, since only `RAD_KVQ_NONE` remains.

`libr4d-bc/CMakeLists.txt` (beside `moe_unit`):

```cmake
# The base E4M3 paged attention (RUM55 C6a): the pinned unit plus the owned launchers, both archs. The gfx1100 pass reads the unit
# through the same shim headers as had_quant_act_fp8.hip; libr3d-bc's native instantiation rewrite is not applied here.
set(attn_fp8_unit ${CMAKE_CURRENT_BINARY_DIR}/units/attn_h256_fp8.hip)
file(GENERATE OUTPUT ${attn_fp8_unit} CONTENT "#if defined(__gfx1100__)\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#endif\n#include <r4d_attn_paged_h256_gqa6.hip>\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/bc_attn_h256_fp8.h\"\n")
r3_unit_flags_for(r4d_attn_paged_h256_gqa6 attn_fp8_flags)   # same r3_read_unit_lines loop as moe_flags
set_source_files_properties(${attn_fp8_unit} PROPERTIES COMPILE_OPTIONS "${attn_fp8_flags}")
# add ${attn_fp8_unit} to HIP_SOURCES
```

`libr4d-bc/registry.cpp` (append to the row table; constraints copied from rad0054):

```cpp
extern "C" int bc_rad_attn_prefill_h256_fp8(const RadArgs*, RadStream);
extern "C" int bc_rad_attn_decode_h256_fp8(const RadArgs*, RadStream);
static const RadConstraint k_attn_prefill_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint k_attn_decode_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"), RAD_CLE("q_len", 10),
};
// rows: {"attn_prefill_h256_gqa6_fp8kv_bc", "attn_prefill", "attn", ..., RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
//        k_attn_prefill_fp8kv, N, nullptr, 0, nullptr, nullptr, nullptr, bc_rad_attn_prefill_h256_fp8,
//        r4d_rad_attn_prefill_h256_scratch, ..., RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT}
//       {"attn_decode_h256_gqa6_fp8kv_bc", "attn_decode", ..., tAttnSplit, ..., bc_rad_attn_decode_h256_fp8,
//        r4d_rad_attn_decode_h256_scratch, ..., 0}
```

The scratch hooks `r4d_rad_attn_{prefill,decode}_h256_scratch` are upstream's exported functions at both revisions (prefill file:251, decode file:340), so the rows reference them directly. Move `tAttnSplit` from libr3d-bc/attn_tunables.h into `components/common/` so both libraries include one definition.

libr3d-bc deletions: the `attn_prefill_h256_gqa6_fp8kv_bc` and `attn_decode_h256_gqa6_fp8kv_bc` rows (attn_prefill_rows.cpp, attn_decode_rows.cpp), and in C6b the `_fp8_qk8/_pv8/_qk8pv8_bc` rows. Update tools/tests/release/test_attn_prefill_in_libr3d_bc.py, and add `tools/tests/release/test_attn_fp8_in_libr4d_bc.py`, which compares the libr4d-bc table with rad0054's archived rows (name minus `_bc`, op, constraints, priority, hooks).

Harness family (tools/lab/radiance/unit_families.toml), so C6a is proved the same way the int8 rows are:

```toml
[family.attn_fp8]
units = ["r4d_attn_paged_h256_gqa6"]
kernels = "attn.*h256.*gqa6"
case = "attn_decode_h256_gqa6_fp8kv"
rows = ["attn_prefill_h256_gqa6_fp8kv_bc", "attn_decode_h256_gqa6_fp8kv_bc"]
[family.attn_fp8.hash]
cases = []
[family.attn_fp8.hammer]
kind = "attention"
row = "attn_decode_h256_gqa6_fp8kv_bc"
query_rows = 8
context = 4096
```

### C2: libr3d-bc wfmt launcher (before archiving rad0046)

`components/libr3d-bc/had_quant_act_fp8.hip` (new; the unit is already in libr3d-bc's `quant_act:r4d_quant_act_fp8` list, so this replaces that generated wrapper):

```cpp
#include "bc_gfx11_compat.h"
#include "bc_gfx11_i8.h"
#include "bc_gfx11_fp8.h"
#include <r4d_quant_act_fp8.hip>
extern "C" __attribute__((visibility("hidden")))
int bc_r3_had_quant_act_fp8(const RadArgs* a, RadStream s) { return rad_quant_act_fp8(a, s, true); }
```

In wfmt_rows.cpp, replace `r4d_rad_had_quant_act_fp8` with `bc_r3_had_quant_act_fp8`. This is the same function body rad0046 adds, so the generated code is identical. Confirm with a card-free object comparison: `llvm-objdump -d --offloading` on scratch copies, never on an install.

### C4: three-rank collective harness case (design; build is card-free, run needs one card)

The harness has no multi-rank family. The host-mailbox all-reduce keeps every rank's scratch and flags in pinned host memory that all cards map. That means three ranks can run as three concurrent streams on **one** card, with the same kernels and the same handshake. Only the timings are not the three-card ones; bit-exactness is what the case proves.

`tools/lab/radiance/collective_case.cpp` (new, built by `unit_harness.py build --family ar3`):

```cpp
// Three host-mailbox ranks of one all-reduce row on one card: three streams, pinned scratch/flags, one launch each.
// Checks every rank's output bit-for-bit against a CPU reduction in the row's documented order; times the slowest rank.
struct Rank { hipStream_t s; void* in; void* out; void* scratch; void* flags; };
int main(int argc, char** argv) {
    Opts o = parse(argc, argv);                // --lib PATH --row NAME --numel N --dtype bf16 --tune AXES --iters K
    Registry reg; reg.load_one(o.lib);         // rad::Registry over just the built plugin
    const RadKernelInfo* k = reg.find_row(o.row);
    std::array<Rank, 3> r;
    for (int i = 0; i < 3; ++i) {
        hipStreamCreateWithFlags(&r[i].s, hipStreamNonBlocking);
        hipMalloc(&r[i].in, bytes(o)); hipMalloc(&r[i].out, bytes(o));
        hipHostMalloc(&r[i].scratch, k->scratch ? scratch_bytes(k, o) : 0, hipHostMallocMapped);
        hipHostMalloc(&r[i].flags, 4096, hipHostMallocMapped);
        fill_seeded(r[i].in, o, /*seed=*/0x51 + i);
    }
    for (int it = 0; it < o.iters; ++it) {
        for (int i = 0; i < 3; ++i) {
            RadArgs a = ar_args(o, i, /*ws=*/3, r, it);   // peer_scratch/peer_flags point at the other ranks' pinned buffers
            if (k->launch(&a, (RadStream)r[i].s) != RAD_OK) return fail("launch", i);
        }
        for (auto& x : r) hipStreamSynchronize(x.s);  // all three must be resident together: grid <= CUs / 3
    }
    std::vector<uint16_t> ref = cpu_reduce_bf16(r, o);        // row's order: shard owner sums ranks 0,1,2 in fixed order
    for (int i = 0; i < 3; ++i) if (!bit_equal(r[i].out, ref)) return fail("mismatch", i);
    print_json(o, time_slowest_rank(r, o));
}
```

`unit_families.toml`:

```toml
[family.ar3]
units = ["r4d_ar_twoshot_Nrank_exact", "r4d_ar_entry"]
kernels = "ar_twoshot.*3rank|ar_twoshot_wide_exact"
driver = "collective_case"              # new key: build and run this driver instead of rad-selftest
rows = ["ar_twoshot_3rank_exact_host"]
[family.ar3.cases]
numel = [524289, 4194304, 41943040]    # the row's lower bound, a decode size, a prefill size
tune = ["nblocks=4,nthreads=256", "nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1"]
```

`unit_harness.py`: add `driver` handling in `build` (compile collective_case.cpp against the built tree's abi/ and core/plugin/ headers, link to the core registry object) and in `run`/`measure` (iterate cases x tune, collect JSON). The `--without rad0032_ts3_duplex` arm then shows what upstream v2.10.1's own pieces-at-any-WS form gives against ours.

2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-19T10:15:51.359357+00:00 (created-by): Created by agent
- 2026-12-19T10:16:03.667728+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T10:27:05.539078+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-19T10:29:05.625321+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:07:52.952283+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:24:15.676769+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-19T11:46:07.085599+00:00 (updated-by): Updated: section:notes
- 2026-12-19T14:11:16.979444+00:00 (updated-by): Updated: section:notes
- 2026-12-19T14:17:37.242657+00:00 (updated-by): Updated: section:notes
- 2026-12-19T14:46:55.914192+00:00 (updated-by): Updated: section:notes
- 2026-12-19T20:49:53.194899+00:00 (updated-by): Updated: section:notes
- 2026-12-19T22:18:28.539948+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:24:34.837427+00:00 (state-transition): State: pending → superseded
