# Verification of cc27/out/f3-wire.md (RUM19 F3 wire table)

Checked read-only against the repo `engines/radiance/components/moe-remote` (R) and the composed tree (S) under `rum19-f0-f1/`. Paths below are relative to those. Nothing was edited; nothing run on a card.

## Method (what "VERIFIED" means here)
1. **Every cite resolved** (script `f3/cites.py`): all 362 `file:line[-line]` cites in the draft name an existing file and an in-range line (0 missing files, 0 out-of-range).
2. **Identifier probe** (`f3/probe.py`, output `f3/wire-probe.txt`): for each cite, the backticked identifiers in the preceding sentence were searched within +-4 lines of the cited range. 294 cites had identifiers; 90 had no hit; I read all 90: they are generic words attached to a later cite (e.g. "Helper", "kernels"), not mismatches, except the two items under WRONG/CORRECTED below.
3. **Content read** of the claim-bearing lines marked **R** in the tables (I opened the lines and compared the sentence). Rows marked **C** are cite-resolved + probe-passed but I did not read the body; treat as likely-correct, not proven.
Verdicts: VERIFIED / WRONG (correction given) / UNVERIFIABLE (not checkable from source, or the draft itself says it did not read it).

## Summary of verdicts
- The draft is accurate on the structure of the wire: Request v26 (256 B, alignas 64, `static_assert(sizeof(Request)==256)` R `moe_remote_shm.h:488-518`), Route 12 B (`static_assert` `moe_remote_shm.h:89`), the publish kernel's route loop and release store, `done_sequence`, the combine plane, the BF16 requirement on `ew`.
- **No row is wrong in its facts about field names/types/offsets.** Three statements are incomplete or over-broad (corrections 1-3), and several things material to F3 are missing (section "Missed").

## 1. Engine -> helper (draft §1)
| draft row | verdict | notes |
|---|---|---|
| 1.1 `placement_epoch`, `generation_slot`, `ticket_id` path (hook.cpp:188-200, 236-239, 267-280; shm.h:491/498; ops.hip:193, 333-334) | VERIFIED (R) | `committed()` `moe_remote_hook.cpp:188`; ledger admit `:236`; `before_pass` `:267`; ops.hip:193 `ticket = *ticket_cell`; :334 `q->placement_epoch = ticket.placement_epoch`. Draft's "ticket_id not read by helper" is TRUE: `ticket_id` has no hit in `r3_moe_worker.cpp`, `worker_*.h`, `moe_lane_*.h`, `moe_remote_shm.h`; only admission/hook/engine files use it (grep). The helper only ever sees `placement_epoch` + `generation_slot` in the Request. |
| 1.1 `burst`, layer map, `drain_request/ack`, `combine[rank]` | VERIFIED (R for bc_moe_remote.cpp:164-176 and hook.cpp:342, 361, 1143; C for the rest) | `drain_request` store `moe_remote_hook.cpp:342`, clear `:1143`. |
| 1.1 seal stamps `ConsumptionStamp` | C | `moe_remote_hook.h:53-60` exists; `ops.hip:871-924` not read. Note the stamps are engine-device memory only (see IPC section). |
| 1.2 Request fields | VERIFIED (R) for struct (`moe_remote_shm.h:488-518`), zeroing of `completion_*` (`ops.hip:329-331`), `status` zeroed `:335`, `combine_generation = k == 0 ? gen : 0` `:368`, `lane_request_valid` (`moe_lane_common.h:60-71`), `row_base` equality across helpers (`worker_combine.h:54-55`), `consumer` checks (`:151-153`) | "helper-0 only" for `combine_generation` confirmed by `k == 0 ? gen : 0u`. |
| 1.2 `completion_sequence/epoch/slot` not written on GPU path | VERIFIED (R) | `moe_lane_reduce.h:162-167` comment, and the stores are in `lane_publish_done` absent. |
| 1.2 `trace[5]`, `stage_trace[3]`, `mailbox_trace[6]` | VERIFIED (R struct) | `moe_remote_shm.h:488-503`, `static_assert(offsetof(mailbox_trace)==208)`. Comment there: mailbox_trace stamps are engine GPU `wall_clock64` ticks, not helper ticks. |
| 1.3 Route (12 B; rank-local expert id; BF16 weight; slot) | VERIFIED (R) | `ops.hip:254-271`: `le = ids[i] - expert_base`, `route[p].expert = le`, `weight_bf16 = ew[i]`. The draft's remark that the struct comment says "global expert id" (`moe_remote_shm.h:85`) while the writer emits the base-subtracted id is **correct and important**. |
| 1.3 "owned routes -> -1" (`ids` mutated in place, `ops.hip:39, 270`) | **WRONG-in-part, correction 1** | `ids` operand is INOUT (`ops.hip:39`) but the mask is conditional: `if (role.mask_local) ids[i] = -1` (`:270`) where `mask_local = in_range && helper_owned && !shadow` and `publish = in_range && helper_owned && consumer` (`route_role`, `moe_remote_shm.h:63-69`). So: (a) in **shadow mode no route is masked** (local compute stays; the helper result is only compared); (b) **every rank masks its helper-owned routes, only the consumer rank publishes them**. The draft's §3.1 and §4 text implies masking == publishing. |
| 1.4 activation slot (E4M3 q + F32 scales; BF16 only when `cpu_ref`) | VERIFIED (R operand list) | operand dtype check `ops.hip:978-982`: ids I32, ew **BF16**, raw x BF16, q E4M3, scales F32, base E4M3. |
| 1.4 "helpers consume group-128 E4M3 even when local GEMM uses rotated int8" (`bc_moe_remote_block.h:86-87, 95-112`) | VERIFIED (R) | line 86-87 comment verbatim; `aq = c.expert_rot ? w.hr.q : w.h.q` `:95-96`; missing-pair is a declare failure `:108-112`. |
| 1.5 release word | VERIFIED (R) | `lane_store_sys_rel` = `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` `moe_lane_common.h:50-52`. |

## 2. Helper -> engine (draft §2)
| draft row | verdict | notes |
|---|---|---|
| result plane BF16 per (helper, consumer) slot, one weighted row per token, unwritten for no-route tokens | VERIFIED (C + R for dst) | `moe_remote_gpu.h:715-717` exists; reduce body `moe_lane_reduce.h:45-147` not read line by line. |
| combine plane FP16 `result_offset[slots+consumer]`, 256-row chunks, fallback `0x7E01` | VERIFIED (R) | `combine_index = slots + consumer` `moe_remote_shm.h:57`; `kCombineChunkRows = 256` `:36`; `kCombineFallback = 0x7E01` `:29`. |
| **`done_sequence` / `lane_publish_done` ("system-scope release, single thread, no other per-request stores", `moe_lane_reduce.h:158-169`)** | **VERIFIED + incomplete, correction 2** | R: `lane_publish_done` at `:158`: `if (blockIdx.x \|\| threadIdx.x \|\| sequence > publish_limit) return;` then `q->trace[4] = wall_clock64();` then `lane_store_sys_rel(done_sequence, sequence)`. The draft omits (a) the **`publish_limit` gate**: `d_publish_limit` is device memory set by the helper CPU while a lane is parked (RAD20); a pre-queued wait released at burst end publishes **nothing** (`moe_lane_reduce.h:150-152` comment; limit set `moe_remote_gpu.h:1298-1300`, `worker_lanes.h:332`, default UINT32_MAX `moe_remote_gpu.h:607`); (b) one unconditional `trace[4]` store into the mapped Request (engine-visible host memory), i.e. not literally "no other stores"; (c) the engine wait is an **exact-equality spin** `load_sys_acq(&done_sequence) != seq` (`ops.hip:441-446`), trapping (`__builtin_trap`) on `helper_fault` or after 4e9 spins, not `>=`. |
| `Request.status` | VERIFIED (C) | engine reads `traced[k]->status != 0 -> __builtin_trap()` `ops.hip:~456` (R). |
| `done_slot/done_epoch` identity | VERIFIED (R) | `publish_done_identity` `moe_remote_shm.h:1191-1203`, called by helper CPU at drain ack (`worker_epoch.h:1124-1125` comment: "once on the lane CPU at the closure ACK, not as per-request helper GPU stores"). |
| `layer_map_consumed`, `helper_fault` | C | cites resolve. |

## 3. Native graph vs wire (draft §3) and §4 gather
| draft claim | verdict | notes |
|---|---|---|
| `ext_router` contract (caller writes ids i32 and ew f32; no router declared) `rad_block_moe_q.h:323-327` | VERIFIED (R) | comment text matches. |
| hand-off hooks at `bc_remote.after_route` (:2232) and `bc_remote.merge` (:2390-2395) | VERIFIED (R) | both lines present. |
| native `ew` is "F32 for sigmoid_router, BF16 otherwise", ext_router writes f32 -> wire hard-requires BF16 (`ops.hip:981`, add :1089, inject :1149) | VERIFIED (R for :981, struct/comment) | The conclusion (an F32-ew router needs a BF16 weight plane feeding publish/add/inject, and publish/add must read the same plane for the route-mark cross-check `ops.hip:549`) follows; DeepSeek's `expert_weights` is declared `RAD_F32` (`deepseek41.cpp:1036-1037`, R). Which architectures actually call the mailbox with F32 ew was not checked. |
| gather writes **in place into `Wire.h.x`** (`gwr = {separate_fp32_combine ? w.moe : w.h.x}` `rad_block_moe_q.h:1739-1740`; issue `:2391-2395`) | VERIFIED (R), with a precision point (see Missed 4) | The gather's read set is `{edn, ew, sorted/inv, sout, sgate}`, its only write is `h.x`/`moe`; `h.x` is not read by it. |
| `moe_mailbox_add` writes exactly the gather's destination (`bc_moe_remote_block.h:231`) | C | line resolves; consistent with the pass skipping `op_gather` when `merge` runs (`rad_block_moe_q.h:2390`, R). |
| "what a separate helper result slot requires" 1-4 | UNVERIFIABLE as a design list; its premises (refuses fused path behind separate FP32 combine) VERIFIED (R) `bc_moe_remote_block.h:74-78`. |
| step gating `bc_moe_remote_wanted(T <= max_rows)` `bc_moe_remote.cpp:143-145` | VERIFIED (R) | `step_rows <= g->max_rows`. |
| "b->step is debug identity" `bc_moe_remote.cpp:174-176` | VERIFIED (R) | verbatim. |

## Corrections (WRONG / over-broad statements)
1. **Masking vs publishing** (draft §1.3 note, §3.1 first row, §4): masking is `role.mask_local` (every rank, not in shadow); publishing is `role.publish` (consumer rank only). Source: `moe_remote_shm.h:63-69`, `moe_mailbox_ops.hip:270`.
2. **`lane_publish_done` is not unconditional**: gated by `publish_limit` (park/burst-end), plus a `trace[4]` store; the engine wait is `!= seq` exact-match with trap-on-timeout (see §2 row).
3. Draft says combine ticket validity cites `worker_combine.h:35-40, 58`; the struct is `:33-40` and line 58 is the `generation_slot` equality in the consistency check, not the epoch comparison; the epoch compare is the neighbouring line 56 (`other.placement_epoch==first.placement_epoch`): cosmetic, content right.

## Missed (material for F3)
1. **Which wire fields are real IPC.** The shared segment is a POSIX shm file: created by the **helper** (`worker_segment.h:32` `shm_open(O_CREAT|O_EXCL|O_RDWR)`, `ftruncate` :37) and mapped by the engine (`moe_remote_hook.cpp:654` `mmap(MAP_SHARED)`), then made device-visible on both sides with `hipHostRegister(Portable|Mapped)` + `hipHostGetDevicePointer` (helper `worker_segment.h:92-96`; engine `moe_remote_hook.cpp:1199`). IPC (cross-process) fields = everything in that segment: Header (`burst`, `helper_fault`, layer map `layer_map_ready/consumed`, `LaneSignal` incl. `request_sequence`, `done_sequence`, `drain_request/ack`, `done_slot/epoch`, `combine[]` signals), `Request`, `Route`, activation slots (BF16/E4M3/F32), result and combine planes, `PlacementControl` (active epoch). **Not IPC (engine-local device/host memory, never seen by the helper):** the `StepTicket` cell and `ticket_id`, the `ConsumptionStamp` ring and mapped seal copy, the `published` scratch, the owner bitmap/binding (`moe_remote_hook.h:96-136`; `ops.hip:193-202`). The helper learns epoch/generation only through `Request.placement_epoch/generation_slot`.
2. **The publish kernel traps** (`__builtin_trap`) on a missing/mismatched ticket or stamp (`ops.hip:195-198`), and the wait kernel traps on helper fault or 4e9 spins; any F3 replacement must keep fail-closed behaviour and cannot rely on a returned status from these kernels.
3. **Completion = a single system-release word with equality**, so a native event cannot replace it without the same release/acquire visibility over the mapped link and the same single-request-in-flight-per-lane invariant (`ops.hip:441-443` comment: "one request is in flight a lane").
4. **In-place gather precision.** `moe_gather` does not read its destination: `h.x` is the block's input plane (normed input, "then the block's delta", `rad_block_moe_q.h:343`) which is dead after the gate_up quantisation; the mailbox publish reads `w.h.x` (raw BF16, host-ref only) **before** the gather, and `moe_mailbox_add`/`inject` run in the gather's place. So a helper-row join can write `h.x` only after publish has consumed it; with `separate_fp32_combine` the destination is `w.moe` and the fused path is refused (`bc_moe_remote_block.h:74-78`).
5. **Publish only on the consumer rank**, mask on all ranks (correction 1) is what makes TP exactly-once; shadow mode runs the helper without masking (so local and helper both compute).
6. The helper reads `Request.status` back as engine trap criterion (`status != 0` -> trap), so helper-side errors surface as an engine trap, not an error code.

## What F3 must provide
- A native-side owner for the **device-resident engine objects** that are not IPC: ticket cell, `ConsumptionStamp` ring (device + mapped seal copy), `published` scratch (layout `published_ticket_offset`), owner bitmap/binding, `inv/rmask/inject_next`, with stable addresses fixed before tape capture.
- The **publish -> (mask all ranks / publish consumer only) -> re-scatter -> local GEMMs -> join** ordering, including shadow mode (no masking), and exactly-once on TP.
- The same **fail-closed device behaviour** (trap on bad ticket/stamp, on helper fault, on timeout) and the exact-equality `done_sequence` wait with its system acquire; plus the `publish_limit` park gate semantics on the helper side.
- A BF16 `ew` plane (or conversion) for routers whose native `ew` is F32 (ext_router, sigmoid router, DeepSeek), shared by publish and add/inject.
- E4M3 + F32 group-128 activation planes for the helper regardless of the local GEMM dtype (rotated INT8 trunks need the extra quantiser or the declare fails).
- A join that writes the gather's destination (`h.x`, or `moe` under a separate FP32 combine) after publish has consumed `h.x`, or injects into the sort planes on the fused path; refusal of fused path behind a separate FP32 combine.
- Real shm IPC unchanged: helper-created segment, engine mapping, `hipHostRegister` on the helper side (a helper without HIP cannot register it).
