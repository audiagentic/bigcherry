---
id: RUM55
order: 0
plan: patching-radiance-upstream
state: pending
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

## Effort & Risk

C1 S, C2 S, C3 S-M, C4 M (blocked on two unverified facts), C5 L (cross-library rows, tune-pin contract, harness gap), C6 L (1,678-line fork, gfx11 native branch, four dependent patches). Risks: (1) the tune-pin hard error at start if any resolved all_reduce row lacks the ts_* axes; (2) removing a patch also changes libr3d-bc's gfx1100 units, because that build copies the composed libr4d; (3) rad0051's de-fork may expose fp8/bf16 behaviour changes upstream made since 2.2 that our fork hid. That is the point, but it needs the attention hash and replay on both architectures before release; (4) C2 moves an anchored edit into an anchored native block: libr4d is pristine, but the block is still re-checked at a bump.

## Standards



## Acceptance Criteria

Every listed patch (plus rad0024) has a recorded disposition. The moved ones are moved and archived with no regression in the unit harness (resources, hash, replay). The patch ids anchored under libr4d/, libgeneric/ and kernelcommon/ at the next triage are reported before (18 at v2.10.1) and after. Each patch that stays records its reason in its README.

## Notes

2026-12-19: created from the owner-approved bump-complexity review. Does not hold the bump (RUM53). The list is from triage anchors; how many can move has not been checked.

2026-12-19 detailed: disposition table, mechanism and clusters C1 to C6 (Detailed Solution). Baseline: 18 patch ids anchored under libr4d/, libgeneric/ and kernelcommon/ at v2.10.1 (the listed 17 plus rad0024). Expected after the plan: rad0017 and rad0044 stay; rad0021 and rad0024 shrink to kernelcommon; the arch halves of rad0049/0051/0052 move to the KV contract. Not verified: the moe fp8a8 launch template's tile parameter and how the helper looks up rows (by name or by op) (C4); whether gfx1201 gdn variants spill on pristine source (C2); whether mode off of the fp8 config needs rad0054's rows; no three-rank collective harness case exists (C5). Open for the owner: refusal_trace in pristine libr4d rows after C3 (accept upstream's own switch?); archive rad0044 by the RUM53 A test; archive rad0053/rad0054 (no shipped config reaches them).

2026-12-19 owner-approved: the KV step (cluster C6) also retires the fp8_v4 and k6_v4 formats and the E4M3 prefill mode. First move the base E4M3 (kv-cache-dtype fp8) paged attention launchers that rad0054 supplies into our own library; then archive rad0054 and rad0053 and remove the attn_prefill_fp8 serving setting and the matching owned prefill rows. Prove the fp8 rows with the unit harness before archiving: the release config qwen27b-tp3-long-q8-fp8 depends on them.

## Change Log

- 2026-12-19T10:15:51.359357+00:00 (created-by): Created by agent
- 2026-12-19T10:16:03.667728+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T10:27:05.539078+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-19T10:29:05.625321+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:07:52.952283+00:00 (updated-by): Updated: section:notes
