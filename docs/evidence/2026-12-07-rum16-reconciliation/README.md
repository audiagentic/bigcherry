# RUM16 programme reconciliation: origin/main

Audit 2026-12-07, `origin/main` `351cc33cf` (#2308), read-only; no builds/cards. Status is for **merged main**, not worktrees. All file references are repository-relative.
Key: **done** = implementation scope complete; **part** = some code merged but acceptance incomplete; **open** = no replacement; **duplicate** = owned elsewhere; **!** = checkbox or note inconsistent with merged code.

## Measurements and limits

- Source baseline `d4c937425`: standard composition **41 patches, 669 upstream anchors, 94 files**; union **49 patches, 794 upstream anchors, 103 files** (`docs/evidence/2026-12-06-radiance-extension-review/README.md:5,24-37`; `docs/evidence/radiance-patch-footprint/footprint.json`). `git diff d4c937425 origin/main -- engines/radiance/patches` finds only #2262 archiving inactive rad0061 and removing its unit-sharing stanza. Thus **669/94 and 794/103 are still the derived patch baseline**, not newly re-run composed measurements.
- Active rewrite sources: **17** `engines/radiance/components/libr3/native/*.rw` plus **2** `libr2/native/*.rw` = **19**; do not count `libr3/native-shelved/*.rw`, which are not built. Helper expert formats on shared native blocks: **2/3** (IQ8R/IQ2 #2228/#2235; W4 has a registered row but not a fully shared block). Targets: standard **530/72**, union **579/73**, active rewrites **0**, helper **3/3** (`RUM16.md:71-80`).
- Critical config gap: `engines/radiance/archs.yaml:18,24,30` names only `libr4d.so`, `libr3.so`, `libr2.so`; `engines/radiance/configs/flashnext-*.yaml:5` name no `libr4d-bc`. The three -bc libraries exist but their rows **cannot win shipped configs** yet (`components/libr4d-bc/README.md:7-12`, `libr3d-bc/README.md:8-18`, `libr2d-bc/README.md:7-12`). The config cutover is **not merged** through #2308.

## RUM16: numbered steps 1-10 (all original boxes unchecked)
| Step | Status | Evidence / remainder |
| --- | --- | --- |
| 1 Shared W4; block-FP8 weight removal | **part !** | W4 row #2276, helper FP8-weight deletion #2280, W4 selector #2285. rad0046 still live; W4 small forms/native block and cutover pending RUM25/26. |
| 2 Native selection/binding/tuning; rad0012 | **part !** | #2285 selects four W4 operations; #2299 adds ordered libraries. IQ8R/IQ2 row names and private pins remain (`components/moe-remote/moe_remote_gpu.h:1498-1552`, `worker_plugin_config.h:11-18`); rad0012 live. |
| 3 Shared selected-weight loading | **part** | IQ8R/IQ2 native executor #2235; RUM14-selected weight source/layout/residency binding for W4 not proved (`RUM26.md:23-39`). |
| 4 rad0054/49/51-53 rows | **open** | All corresponding live `patches/rad00*/patch.py`; RUM21/32 own migration. |
| 5 One collective provider | **open** | rad0017/21/24/32/33 live; no mixed-card replacement verified. |
| 6 Remove libr3/libr2 rewrites | **open** | 19 active .rw; #2306 packages pristine libr3d but config still uses libr3. |
| 7 Upstream hooks | **part** | Hook inventory in extension-review A2 and RUM35 proposal #2303; no accepted native replacement verified. |
| 8 Diagnostics/tuning cleanup | **part** | #2262 archives inapplicable rad0061 (not composed saving); rad0022 and optional diagnostic patches persist. |
| 9 Serving contraction | **part** | Historical golden generator removed #2263; manifest/cache/session layers and rad0011/rad0070 still active (`RUM20.md:48-65`). |
| 10 Optional only if demonstrated | **done (policy)** | RUM15/RUM24 deferred, not prerequisites (`RUM16.md:31-33`). |

## RUM20: one prose step (no checkboxes)
| Step | Status | Evidence / remainder |
| --- | --- | --- |
| B1 Delivery B / S1-S3 plus child closures | **part** | #2263 isolated deletion. No verified single plan/config/manifest authority, typed native admission equivalence or serving-cache reduction. `RUM20.md:20-26,48-65`: RHP09/11/12 qualification retained; RHP13 deferred; no waiver. |

## RUM21: six unchecked steps
| Step | Status | Evidence / remainder |
| --- | --- | --- |
| C1 Classify each patch | **part !** | Extension-review A1/A2 proposes 20 move/retire and 29 hook-needed; per-patch accepted disposition still to be verified, not automatic retirement. |
| C2 rad0054/46/49/51-53 rows | **part !** | rad0046 Hadamard rows registered #2270/#2283/#2298, but no config/card parity; all named patch packages live. |
| C3 Collectives/replay/tuning | **open** | rad0017/21/24/32/33, 0045, 0008, 0012, 0022 remain live; #2285 only fixes W4 selection. |
| C4 Rewrite/renamed wrapper removal | **part** | #2306 adds native libr3d build; 17+2 .rw and renamed registries persist. |
| C5 Diagnostic retirement | **open** | rad0004/23/31/42/55 still in optional compositions; must prove consumers absent and preserve needed test capabilities. |
| C6 Propose generic upstream hooks | **part** | A2 missing-seam analysis and RUM35 #2303 are design only; no patch reduced on hook-equivalence evidence. |

## RUM26: ten checkboxes
| Step | Status | Evidence / remainder |
| --- | --- | --- |
| H1 2.5.0 baseline [x] | **done** | Pin #2241; serve/release #2246 and 2050.0.0; W4 A/B anchor in `docs/evidence/2026-12-06-rum26-w4-anchor/README.md`. |
| H2 Remove block-FP8 weights [ ] | **part !** | Helper weight path removed #2280, but rad0046 patched upstream weight rows still live. E4M3 activations/scales/KV stay. |
| H3 W4 many-row provider [ ] | **done; box stale !** | `moe_gemm_w4a8_rows` and private many-row deletion #2276, W4 row selection #2285; replay/4 Flash-Next engine starts `docs/evidence/2026-12-06-rum26-w4-row/README.md:1-22,90-112`. H4/H5 broader W4 open. |
| H4 Measured small-row form tunable [ ] | **open** | Measured slower cells preserve private path (`RUM25.md:16-25,48-55`); no hard-coded crossover. |
| H5 One native routed-expert block [ ] | **part** | IQ8R/IQ2 #2235; W4 still uses Runner table-selection seam (`RUM26.md:33-40`). |
| H6 All helper ops native registry [ ] | **part !** | W4 GEMM/quant/gather #2285; IQ8R/IQ2 private row lookup, config and rad0012 persist (`RUM33.md:20-27`). |
| H7 Shared selected-weight loader [ ] | **open** | RUM14 dependency; `moe_remote_gpu.h:1551+` still computes stored bytes. |
| H8 Native quant/scatter/gather/reduce [ ] | **part** | W4 registry selection only; mailbox, layout and other independent arithmetic remain. |
| H9 DeepSeek types/layout from graph [ ] | **open** | No generic graph-derived handoff declaration found; IQ2 on native executor is not sufficient. |
| H10 Minimal handoff transport/lifecycle [ ] | **part** | IQ8R/IQ2 native compute #2235; W4 execution, pins and format-specific logic remain. |

## RUM32: eleven unchecked steps
| Step | Status | Evidence / remainder |
| --- | --- | --- |
| K1 libr4d-bc rotated FP8 [ ] | **part !** | Built/registered #2270 (`components/libr4d-bc/registry.cpp:23-44`); selection and rad0046 byte parity on card unproven. |
| K2 libr3d-bc rotated FP8 [ ] | **part !** | Scaffold #2284, IQ8R row #2293, FP8 row #2298 (`components/libr3d-bc/registry.cpp:33-62`); no card parity. Do **not** select unproven IQ8R for 27B. |
| K3 gfx11 config/layout matrix [ ] | **part** | Width evidence #2288 and sweep harness #2300; not a complete model/weight-layout matrix. |
| K4 Native dense/GEMM/GDN [ ] | **part** | #2306 packages untouched upstream libr3d; row selection/layout/parity per family unqualified. |
| K5 Mixed-card collectives [ ] | **open** | No native cross-rank parity or equivalent deployment; old patches persist. |
| K6 rad0054 prefill products [ ] | **open** | No moved/selected replacement. |
| K7 rad0049 page-4 [ ] | **open** | No moved/selected replacement. |
| K8 rad0051-53 packed KV [ ] | **open** | Core physical-layout hooks remain. |
| K9 Multi-library helper + rows [ ] | **part !** | Ordered loading #2299, W4 selection #2285; `archs.yaml:18,24,30` lists no -bc, IQ8R/IQ2 names/private exports remain. |
| K10 libr2d-bc [ ] | **part !** | #2283 builds gfx1030 rotated FP8 row; helper list, card byte and selection proof open. |
| K11 Remove libr3/libr2/wrappers [ ] | **open** | 19 active rewrites; current fallback still necessary. |

## Adjacent plans, mismatched notes and unknowns
- **RUM25** `Steps` empty (`RUM25.md:20-23`) although Notes:48-55 define small-row migration; retain per-card no-slower A/A gate.
- **RUM33** W4 registry selection [x] #2285, but synthetic W4 `rad-kbench` and prefill-only parity still [ ]. Its issued-row [x] **overclaims**: `moe_remote_gpu.h:1441-1453` logs the selected row at start, not the actual launch; #2287 drops rocprof issued-kernel check.
- **RUM34** all five steps open; #2300 adds sweep tool, #2306 packages libr3d, neither implements cost-based candidate selector. **RUM35** all five open, upstream-first decision pending (#2303).
- **RUM21 notes contradict themselves** about deleting versus retaining `native-shelved` (`RUM21.md:55-62`); bc-iqr origins and test contract must be migrated before any deletion.
- Unverified: -bc card parity/selection after cutover, upstream hook acceptance, all-four-model temperature-0 and capacity proof, current measured production latency. No builds/tests/device use in this audit.
