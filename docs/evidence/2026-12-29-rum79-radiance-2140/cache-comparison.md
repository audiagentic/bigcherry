# RUM79 step 3 · Radiance 2.14 cache decision

**Keep BigCherry’s prefix index, host tier and bounded save together.** Compile owned PrefixCache, IdleTiers, file and rank-aware TierExec units in place of upstream’s behind the 2.14 interfaces. Keep upstream request hashing, scheduler and admission where equivalent. One registry and writer. No placement policy inserted into upstream loops.

Source review of v2.13.0 → v2.14.0 (9de96b5f) against BigCherry with #4045 (9ce2dde7b). No intervening kv-cache component changes on origin/main a98695825 since the branch point. Host tiering already existed in 2.13. No claim of a speed advantage over 2.14.

## What survives

| Case | Radiance 2.14 | BigCherry with #4045 |
|---|---|---|
| Long sessions under pressure | core/mem/kvtier.cpp 99–118, 165–196, 420–474 wants a copy of each eligible unbacked device entry. Recency and depth rank victims. Low-value copies may be refused. RAM duplicates live VRAM. | Selectable copy-all or overlap. Overlap keeps a clean eviction window at least as large as scheduler reserve plus host-only history. Approximate distinct capacity V + H − window. Returned within one RAM turnover first, newest use next, deeper ends evicted on ties. Refusals advance the clock. Strict cycles larger than capacity can defeat recency. |
| Reclaim | Normal copy budget and synchronous flush on shortfall (engine.cpp 4133, 4188). | Extra prompt writeback on eligible steps, configurable window, wait count and duration. |
| Changed history | Chained keys match only through the unedited prefix. Stateful models also need a reachable snapshot. | Same boundary. Explicit loss accounting on failed restore and optional publication during prefill. Session identity alone proves no hit. |
| Checkpoints | Exact and nearest, interval ladder and draft-window support predate the bump. Optional new reply checkpoint below. | Resumable slot budgeting, drafter coverage defaults and restored-token accounting. A surviving KV chain alone cannot resume a recurrent model. |
| Empty leading rank | core/runtime/tierexec.cpp 57–77 still lacks our rank selection and rejects an empty group list. | Rank-local mapping, participation with zero local KV and strict verification on data owners. |
| Restart | Whole eligible host image with identity, geometry, checksum, adapter exclusions and checkpoint pins. New loader trims incomplete chains. | Retain validation and adopt shorter-arena fix. Select self-contained recent chains with usable snapshots under a byte limit. |
| Switch | Shutdown flush and prefix file. Idle unload does not allocate shared space across models. | Managed RAM directory, optional disk overflow, observed mailbox reserve, rank by row’s own last block, charge shared starts once, flush in chunks, continue past failed copies, one final write and visible failure status. |

Stock cannot guarantee a resumable recent conversation when a whole image cannot fit. Reweighting victims cannot remove duplication of live device entries. Those structural gaps settle the choice without a speed run. Existing reduced 2.13 runs illustrate the stakes only. Glimmer went from 3/9 to 9/9 returns with both slot count and policy changed. NemoChonk had 263 slots in both arms and restored 98,256 tokens instead of zero at the intermediate distance. #4045 alone does not switch all layout defaults.

## Upstream changes to carry over

| Source | Decision and reason |
|---|---|
| core/sched/mem_iface.h and core/mem/prefix.cpp | Keep upstream key construction including cross-attended encoder items without placeholder runs, range guards, monotonic span cursor and bounded request memoization. Otherwise different clips can alias. Test an interior edit and changed media independently. |
| prefix.cpp take_over and stamp_chain | Refresh takeover and ancestor TTLs while promoting only the deepest checkpoint in LRU. Promoting every rung crowds out other conversations. |
| prefix.cpp expire and reclamation | Protect the newest whole chain and snapshots under shared roots. Skip uncommitted, issued and saving slots. Replace sweep_root with bounded per-root phases. Mark sibling pins before cutting tails, revalidate touches after yielding and skip live or held blocks to avoid duplicate restores. |
| prefix.cpp and kvtier.cpp | Adopt release of old refs on successful rebinding, pending-copy exclusions, batched touches, forgets, residency and drop masks, reusable trim scratch and deferred pinned-victim cleanup. Preserve parent and hold invariants. Decline duplicate-all as sole placement because it removes overlap. |
| runtime/tierexec.cpp | Carry over rounded arena sizes, partial allocation unwind, draining active copies before staging or event reuse, event cleanup and host fallback if record or wait fails. Preserve replicated-group hashing scoped to tier storage, separate parcel handling and common FNV helper. Keep stronger rank checks. |
| sched/scheduler.cpp and admission | Keep upstream invalid-slot and buffer checks, exact-grid rounding for unaligned chunks, deferred-release wait and retry on free-space growth, whole-only admission while feasible, parcel cleanup, failed-row reset and draft-prefill skip guards. Preserve final publication on finish and cancel. Keep the optional earlier publication hook. |
| geometry | Keep tail64 eligibility checks (nearest, 16-token quantum, linear state, interval at least 8192, no span) to prevent unsupported resumes. |
| engine.cpp 2921, scheduler.cpp 1253, prefix.cpp 1833 | Keep optional --reply-snapshot and supply its reservation behind the component interface. It checkpoints the last complete reply quantum past the prompt and protects the prompt tip on retry, avoiding some replay of generated text. Leave off. Requires one engine rank, nearest sliding-window snapshots, slots, covered draft history, no skipped context and no linear or convolution state. Four TP layouts fail the rank condition. Flash-Next uses convolution state (qwen4exp_fp8.cpp 1134). No current production layout qualifies. |
| prefix_file.cpp | Take common identity and age handling, consistent row and checkpoint collection with reserved slots excluded where required. On load truncate at first missing block, cap tokens and discard rows missing their root even without recurrent state. Reject the unbounded whole-image writer for managed saves because it loses recent work under folder pressure. |

## Bump cost

Production patch edit objects in scope, including edits to upstream tests. These count maintenance sites, not failed applications.

| Patch | Edits (tests included) | Remaining requirement |
|---|---:|---|
| rad0076 | 8 (4) | rank-aware tier addressing |
| rad0078 | 5 (1) | fresh session observations, upstream still caches for five seconds |
| rad0079 | 7 (1) | mark failed rebind as cut and account for loss beyond upstream drain/free/forget |
| rad0080 | 28 (4) | restored-token accounting |
| rad0081 | 32 (8) | strict verification beyond debug checks |
| rad0082 | 137 (15) | component policy, sizing, save and metrics |
| rad0083 | 28 (3) | pending prompt publication |
| rad0132 | 13 (5) | empty leading rank |
| rad0142 | 7 (2) | eligible block drafter coverage by default |
| rad0143 | 16 (5) | prompt copy scheduling alongside expert prefetch |
| Total | 281 (48) | 233 non-test edits, 165 edits in rad0082 and rad0083 combined |

No complete patch in this scope is redundant. Drop duplicated mechanics wherever the interface supplies them. Excludes experiments, ABI and unrelated logging. Stock alone costs zero local edits and loses the requirements above. Target zero edits inside upstream cache loops. Retain build selection, configuration, publication and statistics hooks and move tests with their owners. Count actual boundary edits after porting before claiming savings.

Before release test shared roots across yielded expiry, changed media and history, cancelled restores, empty rank zero, smaller reload arena, partial copy failure and a folder with room for 1.5 images. Check the last three conversations after a full-cache switch. No production changes follow from this review.
