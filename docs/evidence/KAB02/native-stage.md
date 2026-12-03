# H13 native offline staging manifest (KAB05)

Offline preparation ready to ship: **yes** (reviewable manifest only).
Native artifacts staged: **no**. Native-stage/device readiness: **no**.
No build, plugin load, GPU/sensor/lease access, installation, activation,
commit, push or release operation was performed. No tools/lab files were added.

## Frozen inputs and missing receipt

Installed release `bc-radiance-2041.11.1` bundle identifies upstream
`fe12b49a610b6b7f57f747a84369441a258fabe3` (2.4.1), installed source slice
`6e821a3b9ffc7f892122e86517e61e23`, build plan
`01f78a4afa5c2d02ac1287c8ac84e859`, effective build
`d10ea67bb26b906ec1dff7f56722bae7`.
The exact composed source receipt/tree and build directory are absent in the
searched work-root sources/builds stores. Other same-pin source receipts exist;
none matches this source slice. They are not reusable substitutes.

Available BigCherry input Git trees: engine
`cd2b2681f48bfe7088476a449de97152ad0603fb`, config
`1639665d73b24f1532073e29b0263396a6fb3fa6`. These are repository inputs,
not the composed upstream source tree. Restore the original materialization
plan, ordered patch content identities, source-tree OID/attestation and build
plan/effective configure receipt through `bigcherry.source.workspace` and
`bigcherry.build`; verify the resulting source slice before reuse. No raw
archive extraction or alternate pipeline is prescribed.

Installed metadata SHA256:
`668f824424431e7b4b679e1f0cf988fc91d9478ec7d06705051c0a3b872a0d5b`.
Packaged engine SHA256:
`7b71256c2b78c0194a08daac053fde312f3e67c6666db5886701bb53f16afb62`.
The metadata/source engine hash is
`34d1ce9aab3645aad5c3b4611e5e9d88e75276e39a136a58d7e4d0746120c187`;
bundle `source_binary_sha256` explicitly distinguishes it from packaged bytes.
Installed libref SHA256:
`918edc63a96e665b481ea52fd9a8d1234451d54e5d0b53bff81d1ce80bc12038`,
matching the bundle. Read-only disassembly of `rad_plugin_abi_version` returns
47. Upstream `abi/rad_abi.h` declares 46; managed composition changes it to 47.
A standalone upstream provider/tool cannot be mixed with installed ABI47.

Receipt toolchain: GCC/G++14, Ninja1.11.1, CMake3.28.3, ROCm stack rocm-7-2,
SDK7.2.4 digest
`b811dea988c46e94df2fdecfb1d4fbfe0b23cc3d83ebe05c51b676855ab9d062`.
Compiler and SDK paths exist locally; current executable content identities and
SDK identity have not been independently revalidated. Revalidate before build;
existence is not identity. Raw host paths and complete receipts remain external.

## Exact row support, inspected without loading a provider

The installed upstream pin already contains `libhalo`; no newer pin is needed
to obtain this hook. `libhalo/halo_rows.cpp` cMoeGemmW4I8 and row
`moe_gemm_w4a8i8` declare op `moe_gemm_q`, dtype `w4nl64a8i8h`,
M>=1, N%64=0, K%128=0, 1<=E<=65536, TK>=1, group128,
a_group128 or256. M1/E512/TK10/N1280/K2560/a_group128 passes these static
constraints. Gate/up uses two parts. `halo_moe_gemm_q.hip` implements
`halo_rad_moe_gemm_w4a8i8`; it is not a missing stub.
`libhalo/CMakeLists.txt` includes that unit and restricts targets to gfx11;
request exact gfx1100, never auto-enumeration. This does not prove an executed
row, numerical correctness or performance.

Implementation checks also require `N_class % (64 * parts) == 0` and
`K_class % a_group == 0`. Both expert classes use N1280/K2560 with
parts2: 1280%128=0 and 2560%128=0. For token-order gate/up, M1 with
top_k10 produces T10 output rows; activation INT8, activation scales F32,
output BF16, sorted route indices and expert offsets I32 are required.
The activation/scale/output pitches must pass `halo_rows_pitch`; route storage
must hold at least T10 indices and E+1=513 offsets. Each class's weight and
scale tables must have valid rank3 views, unit inner stride, sufficient expert,
N and K extents, and the provider's packed W4NL64/E4M3 scale layout. These are
fixture requirements, not proof that any current fixture satisfies them.

Upstream file SHA256 values, reproducible with `git show "$PIN:$FILE" | sha256sum`:

| File | SHA256 |
| --- | --- |
| libhalo/CMakeLists.txt | 73be1fd88bb1521aa5694e1bf13c41e9a14997c31942fbd2f39c0731ce4c0295 |
| libhalo/halo_rows.cpp | 53a548bcf01f5c2d805511aad7b3efb90480238daccd76dd5c26cfa143292c02 |
| libhalo/halo_moe_gemm_q.hip | a030affae7a97714a99d9f83df348dd0c3c9cb8b2587b61e261424439f18176c |
| libhalo/halo_stubs.cpp | afa917e8f703aac22776ce27f8987003976f11351499d65c516f81affef24473 |
| abi/rad_abi.h | f54f12174a940f2824cf3de11e5713ed6e8ce86b1cb367caae08f584783c53c5 |
| tools/CMakeLists.txt | 59b786c2729d40ffed9182934ef5dad6536f1735371494f3bfd91d146e4b38d6 |

## Existing owner invocation and gates

No matched libhalo was found in the searched builds, builds-rum22, releases
and release-assets roots. Installed rad-kbench/libhalo are absent; installed
libref alone does not supply a matched set. Nothing was copied or rebuilt.

The existing owner is `bigcherry.campaign.lane.execute_campaign_lane`,
`CampaignLaneExecutionSpec`, over `bigcherry.build`; CLI `build` delegates to it.
Required request fields after receipt restoration and lead approval:

```python
CampaignLaneExecutionSpec(
    source_name="radiance", build_name="stock",
    platform_name=APPROVED_GFX1100_PLATFORM,
    architectures=("gfx1100",),
    binary_relative_path="bin/rad-kbench",
    validation=None,
)
# execute_campaign_lane(spec, cfg=approved_cfg, context=matched_context,
#                       store=store, run_id=unique_run_id)
```

This is the exact existing API shape, not an invocation executed here.
`approved_cfg`/context must reconstruct the installed engine/config input trees
and verify source slice equality before compilation. Do not set a dirty-source
bypass. The future platform must explicitly resolve RAD_GPU_TARGETS=gfx1100,
GCC14 and the verified SDK. Engine runtime-targets currently requests `all`,
which builds matched libref/libhalo plus other runtime targets; the primary
binary request adds rad-kbench. A build with this target/architecture request
gets a NEW build identity; never relabel it as the installed gfx1201 build.

There is no currently selected gfx1100 platform in this recipe. Existing
linux-radiance targets gfx1201; `--arch gfx1100` is a subset filter and cannot
turn it into gfx1100. Do not run that command or invent `build --target`:
the CLI rejects the retired target flag. After the owner registers/approves
the platform, the supported command shape is:

```bash
export ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99
bigcherry --engine radiance build \
  --lane "radiance:stock:${APPROVED_GFX1100_PLATFORM}" \
  --arch gfx1100 --binary-relative-path bin/rad-kbench
```

**Not runnable yet:** the platform name is a required approved input, not a
new recipe silently created here. Before launching this heavy command, a later
coordination check must establish that it will not interfere with another
actor's measurement. No model/runtime smoke argument is supplied.

If the owner chooses a narrow target set instead of runtime `all`, it must
register that request in the existing identity-bearing owner configuration;
do not mutate a published build directory with an ad hoc ninja command.
The build owner already emits CMake commands and records requested targets;
no new build wrapper is needed.

After a successful matched build, hash the executable, ordered libhalo/libref,
ABI header, source attestation, effective configure, compiler and SDK receipts.
The lane's runtime owner is `bigcherry.campaign.runtime_bundle.build_runtime`;
it builds the declared runtime targets in the same build tree, and creates the
build's runtime home. A future private lab staging handoff under `$BC_WORK_ROOT`
must bind `bin/rad-kbench` to that build's `radiance_home` containing
`kernels/libhalo.so` and `kernels/libref.so`, with shared-library closure and
receipts. This audit does not establish a public command that exports such a
private kbench home; do not interpret `build_runtime` as a staging-only API.
No existing runtime-bundle receipt for this request was found; no unverified
copy command is claimed as ready. Validate ELF dependencies/code-object gfx1100
and consistent ABI47 offline first. Loading, actual provider selection, checked
execution and numerical correctness remain later device gates.

## Lead decisions and verdict

1. Supply/authorize restoration of the exact installed composed-source/build
   receipts from their owning archive. If unavailable, explicitly approve a
   newly composed matched source/build against the installed pin and input
   trees; review its new identities. This task makes no such source decision.
2. Approve an owner-managed gfx1100 platform and either existing runtime `all`
   or a properly registered narrow target request. Current configuration cannot
   express the requested CLI lane without that input.
3. Coordinate the later heavy build with other measurement actors before launch.

Preparation is complete as an offline manifest and handoff. Artifact staging
remains blocked by these inputs; device readiness is no. Other KAB02 fixture,
legacy execution, oracle, analyzer and measurement-policy blockers remain.

## Source audit anchors and integration gate

At upstream pin above: `libhalo/halo_rows.cpp:5537` defines the constraints,
`:10157` binds the row to the implementation; `libhalo/halo_moe_gemm_q.hip:1231`
defines the launcher, `:1261` reads parts/expert/top-k, `:1280` checks per-class
geometry and `:1971` exports the INT8 entry. `libhalo/CMakeLists.txt:27`
filters gfx11; `tools/CMakeLists.txt:75` registers rad-kbench.
Repository owner references: `tools/bigcherry/campaign/lane.py:91` (spec),
`:912` (execution API), `tools/bigcherry/campaign/planner.py:140` (architecture
subset refusal), `tools/bigcherry/cli/main.py` (`build_parser`, supported flags),
`tools/bigcherry/campaign/runtime_bundle.py:104` (runtime build owner),
`engines/radiance/engine.toml:24` (runtime all),
`engines/radiance/recipes.toml:210` (gfx1201 platform), and
`engines/radiance/patches/rad0048_abi44_kv_contract/patch.py:282` (ABI46→47).
Line anchors are audit navigation; the pinned file hashes above bind upstream
content. CLI syntax and planner refusal were checked directly without invoking
the build handler.

KAB05 replaces only the erroneous local offline-manifest KAB03 identity through
Planning authority; original content/history is preserved in KAB05. Canonical
KAB03 remains H13a's separate task. The author ledger event is retained unchanged;
a clarifying event links this slice to KAB05. PR2143 was open at this audit's
integration check: no origin/main integration attempted. Recheck its merged
state and integrate fresh origin/main with `--no-commit` before publication;
resolve any resulting conflicts and rerun guards. This gate is separate from
the offline manifest's source-backed review readiness.
