# Verification of cc27/out/f3-ownership.md (retained transport headers vs Runner / hip vs native Ctx and rad_event)

Read-only check against R = `engines/radiance/components/moe-remote` and S = the composed tree `rum19-f0-f1/src`. `comp/` in the draft = R. Nothing edited or run.

## Method
1. All 121 cites resolve to existing files and in-range lines (`f3/cites.py`).
2. Identifier probe (`f3/probe.py`, `f3/own-probe.txt`): 97 cites carried identifiers; 9 had no hit; I opened all 9: false alarms (generic words), and the specific lines checked below.
3. **hip audit by grep** over every header in R (`grep hip*`, counts below): the independence claims were tested directly, not from the draft's reading.
4. Spot reads (R) of: the native device ABI (`rad_device.h`), `Ctx` accessors, `bc_moe_remote.h` hook ABI, each cited hip call line in `moe_remote_hook.cpp` / `moe_remote_gpu.h` / `moe_mailbox_ops.hip`, include lists of the ten headers.
Verdicts: VERIFIED / WRONG (correction) / UNVERIFIABLE.

## 1. Native API (draft §1)
| claim | verdict | evidence |
|---|---|---|
| `RadEvent = void*` (`rad_device.h:17`), `RadStream = void*` (`rad_types.h:341`) | VERIFIED (R) | both typedefs found. |
| native surface `rad_device.h:62-77`; `rad_event_query` 1/0/<0 (line 70), `rad_event_sync` 71, `rad_dev_alloc/free` 55-56, `rad_dev_host_ptr` 59, `rad_dev_props`, `rad_dev_set` 47 | VERIFIED (R) | listing matches; memory kinds are `RAD_MEM_DEVICE/HOST_PINNED/HOST/HOST_MAPPED` (`rad_device.h:19`). `rad_event_create(RadEvent*)` has **no flags parameter** (scope is chosen internally: `rad_event_create` = HOST_WAIT `dispatch.cpp:933`, `rad_event_create_local` = LOCAL `:934`, `device.h:28`); the public API has `rad_event_elapsed_ms` (the draft's "no timing flag exists natively" is right for creation flags; elapsed time is available). |
| Ctx accessors (`ctx.h:256, 279-291, 294, 468-470`), arena levels (`:472`) | VERIFIED (R for 256, 279, 294, 468) | `bc_moe_remote_issue` at :256 is the setter of the generation+ticket only. |
| engine passes its stream: `bc_moe_remote_before_pass(..., stream_)` `ctx.cpp:1564`; `bc_moe_remote_rank_done(..., r->ctx.stream())` `bc_moe_remote_engine.h:99`; ABI comments `bc_moe_remote.h:71-73, 78, 87-89` | VERIFIED (R) | ABI text "on lane 0 before capture/replay" present. |

## 2. Per-header findings (draft §2)
Test applied: (a) hip token grep over the header, (b) its `#include` list, (c) read of the cited lines.
| header | draft verdict | my verdict | evidence / correction |
|---|---|---|---|
| mailbox_completion.h | retain unchanged | VERIFIED | only vendor text is `#if defined(__HIPCC__)` attribute (`:11`); includes `moe_remote_hook.h`, `moe_remote_shm.h`, `<cstdint>`. The `published` scratch is hipMalloc'd in the hook (`moe_remote_hook.cpp:1259`, R). |
| owner_generation.h | retain | VERIFIED | zero hip tokens; includes `admission_ledger.h`, `moe_remote_shm.h` + std. The HIP uploader it feeds is in `moe_remote_hook.cpp` (hipStream_t `:52`, hipEvent_t[2] `:53`, `hipStreamCreate` `:606`, `hipMalloc` `:608`, `hipHostMalloc` `:616`, `hipEventCreate` `:619`, `hipMemcpyAsync` `:587`, `hipEventRecord` `:593`, `hipEventQuery` `:574/776/1421`, `hipEventSynchronize` `:1244`: all verified line by line). |
| generation_close.h | retain | VERIFIED | zero hip; includes `admission_ledger.h`, `<atomic> <chrono> <thread>`. |
| worker_combine.h | retain (sole external symbol `stopping()`) | VERIFIED, with a **hidden include-order dependency**: line 10 says "Included only by r3_moe_worker.cpp, after worker_container.h (stopping())"; `stopping()` is in `worker_container.h:12` (anonymous namespace; that header includes `experts.h`, the serving container reader). The header is not self-contained; F3 must keep that order or supply `stopping()`. Zero hip; includes futex/syscall/ctime/`combine_f16.h` (the latter is host AVX: `<immintrin.h>`). |
| hook_identity.h | retain | VERIFIED | std-only includes, zero hip. |
| admission_ledger.h | retain; prove() already uses rad_event | VERIFIED | zero hip tokens (the header text "no HIP" is a comment); `RadEvents`/`RankCompletion` binding at `moe_remote_hook.cpp:107-114` (`using Event = RadEvent;`, `using RankCompletion = ...<RadEvents>;`) (R); `prove` contract `admission_ledger.h:167-173` (R). Includes `moe_remote_hook.h` + `moe_remote_shm.h`. |
| moe_remote_shm.h | retain | VERIFIED | `__host__ __device__` macro only under `__HIPCC__\|\|__CUDACC__` (`:390`); no hip call. |
| worker_slot_pool.h | retain via injected `Allocator` | VERIFIED | one hip token, a comment (`:26` "hipMemGetInfo"); production allocator is `Runner::HipSlotAllocator` (`moe_remote_gpu.h:1350-1353`, hipMalloc) injected at `:372-373` (R). Includes `worker_residency.h` + std. |
| worker_move_slots.h | retain; native supplies `Operations` | VERIFIED | zero hip tokens (comment `:3`); `enum class Event {PENDING, COMPLETE, FAILED}` `:14`, `struct Operations` `:15`. It also includes `worker_epoch.h`. Runner implements it with `copy_stream_/copy_event_/move_host_` (`moe_remote_gpu.h:1361-1363`): hipStream_t, hipEvent_t, pinned host (R). |
| worker_epoch.h | retain; events as bools | VERIFIED | zero hip tokens (comments `:3`, `:1050`); `HelperMigration` pure-virtual comment `:974-976`; "Slice C drain identities... on the lane CPU at the closure ACK" `:1124-1125`. |
| moe_remote_hook.h (seam) | PODs | VERIFIED | includes only a `__HIPCC__` attribute `:67`; `R3MoeMailboxDevice` raw pointers; `r3_moe_ticket_launch` `:140`, `r3_moe_seal_launch` `:146`, `r3_moe_owner_generation_*` `:175-178`. |

**Draft §5 claim "all ten retained product headers are free of hipStream_t/hipEvent_t and raw hip calls": VERIFIED for those ten + the hook header.** The claim is true only for that list; see "Missed" for the other headers in R that are not.

## 3. Raw hip flags (draft §4)
| claim | verdict | evidence / correction |
|---|---|---|
| 4.1.1 `hipLaunchKernelGGL` for ticket setter and sealer with `(hipStream_t)stream` cast of the native RadStream, comment "deliberately not r4dchain*: AQL emits its barrier bit" (`moe_mailbox_ops.hip:1318-1329`) | VERIFIED (R) | exact. |
| 4.1.1 implication that the five mailbox ops are "already registered rows" (so only ticket/seal/Runner kernels need rows) | **WRONG in implication** | the mailbox rows' launch bodies are themselves raw HIP: `moe_mailbox_ops.hip` has **19** `hipLaunchKernelGGL` sites and 23 `hipStream_t` mentions, all casting the native `RadStream` (e.g. `:1006-1015` stage/publish, `:1053` mask_ref, `:1065` add_wait). "Registered row" here means a `RadKernelInfo` entry whose launch function calls HIP, not an AQL-native kernel. The ticket/seal functions are the same pattern, so the whole engine-side set (9+ launch sites) shares one issue: HIP launches on an AQL stream. |
| 4.1.2 `hipStreamWaitValue32` `moe_remote_gpu.h:719-722` | VERIFIED (R) | `hipStreamWaitValue32(w.stream, request_seq, sequence, hipStreamWaitValueGte, 0xffffffffu)`. No wait-on-value in `rad_device.h` (grep: no stream-wait/launch API). |
| 4.1.3 `hipFuncGetAttributes`/`hipOccupancy...` `moe_remote_gpu.h:61-74` | VERIFIED (R) | `hipFuncAttributes attrs{}` at :61, `hipOccupancyMaxActiveBlocksPerMultiprocessor` at :74; also `gemv_geometry.h` carries `kernel_static_bytes // hipFuncAttributes.sharedSizeBytes` (:186) (a comment-level dependency, retained per deletion-impact.md). |
| 4.1.4 `hipDeviceGetAttribute` `moe_remote_hook.cpp:1250` | VERIFIED (R) |  |
| 4.2.5-11 owner-generation, migration upload, lane resources, `hipMemGetInfo`, `hipGetDeviceProperties`, `hipSetDevice`, `hipHostGetDevicePointer`, `hipMemcpy` sync, `hipEventDisableTiming` and their native mappings | VERIFIED (R for each cited line; lines 272, 475, 478, 502, 530, 1361-62 start a multi-line statement so the token is 1-2 lines off) | mappings correct: `RAD_MEM_HOST_MAPPED` + `rad_dev_host_ptr` for pinned-mapped; no kernel-timing create flag. |
| §6 "UNVERIFIED" list | accurate | the draft itself states these were not read. |

## Missed (material for F3)
1. **Retained-transport headers that DO contain hip types or calls** (counts by grep over R): `moe_lane_host.h` (hipEvent_t x3, hipMalloc/hipFree/hipHostMalloc: `Buffer`, `LaneWork`), `moe_remote_gpu.h` (Runner: ~136 hip tokens, 37 `hipLaunchKernelGGL`, 60 `hip_ok`), `worker_segment.h` and `worker_harness.h` (`hipHostRegister(Portable|Mapped)`, `hipHostGetDevicePointer`, `hipHostUnregister`: the **helper's mapping of the shm segment** `worker_segment.h:92-96, 123`), `worker_bootstrap_timing.h` (`hipMemcpy`), `worker_selftest.h` (42), and device-code headers that include `<hip/hip_runtime.h>` and use `__hip_atomic_*`: `moe_lane_common.h` (incl. `lane_store_sys_rel` `:50-52`), `moe_lane_reduce.h` (`__hip_atomic_fetch_add/store` `:35-38`), `route_compact.h`, `step_ticket_kernel.h`, `mailbox_inverse_kernel.h`. These are device/Runner code, not in the "ten", but any F3 plan that says "headers have no hip" must say which set.
2. **`done_sequence` release (`lane_publish_done`, `moe_lane_reduce.h:158`)**: `lane_publish_done` has no non-HIP counterpart: it uses `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` via `lane_store_sys_rel` (`moe_lane_common.h:50-52`), is gated by the helper-set `publish_limit`, and the engine's matching wait is an exact-match spin with `load_sys_acq` (`moe_mailbox_ops.hip:441-446`). The release is the *only* helper-GPU-to-engine completion; a native event cannot replace it (events are host/stream constructs; this is a mapped-memory word acquired inside an engine kernel).
3. **`stopping()` hidden dependency** of `worker_combine.h` (above) and that `worker_container.h` pulls `experts.h` (the serving reader) into the helper binary.
4. **Where `hipStream_t` really enters**: engine side only through the `void* stream` casts in `moe_mailbox_ops.hip` (19 launches) and `moe_remote_hook.cpp` owner uploader (`hipStream_t owner_stream` `:52`); the headers pass `void*`. The draft's statement "the existing `void* stream` parameters are already type-compatible" is true for the typedef, but the callee casts to `hipStream_t` and launches with `hipLaunchKernelGGL`, relying on the native stream being HIP-compatible (the comment at `:1318` says it is AQL).
5. `rad_event_create` takes no flags in the public ABI; HOST_WAIT vs LOCAL is fixed by which function is called (`dispatch.cpp:933-934`); the owner-generation upload needs the HOST_WAIT one (host `rad_event_query`).
6. Shm segment creation is by the **helper** (`shm_open O_CREAT|O_EXCL` `worker_segment.h:32`); engine maps it (`moe_remote_hook.cpp:654`): ownership of the segment lifetime is helper-side.

## What F3 must provide
- Keep (unchanged, by grep-verified independence): `hook_identity.h`, `generation_close.h`, `admission_ledger.h`, `owner_generation.h`, `worker_epoch.h`, `worker_slot_pool.h`, `worker_move_slots.h`, `worker_combine.h` (with `worker_container.h` ordering), `mailbox_completion.h`, `moe_remote_shm.h`.
- A native `RadStream`/`rad_event` implementation of the hook's remaining HIP: the owner-generation uploader (stream, events x2, pinned staging, async H2D, host `rad_event_query`), `hipHostGetDevicePointer`/pinned-mapped allocations (`RAD_MEM_HOST_MAPPED` + `rad_dev_host_ptr`), `hipMalloc`s of the ticket/stamp/published/owner buffers (`rad_dev_alloc(RAD_MEM_DEVICE)` or Ctx arena with stable pointers), VRAM/props queries (`rad_dev_props`).
- A decision for the **launches**: the ticket setter, seal, and all five mailbox ops launch HIP kernels on the native RadStream by cast; either keep that explicitly (proving the cast is valid on the AQL stream with barrier handling) or re-express them as `RadKernelInfo` rows launched through the native row interface. No native API launches an arbitrary function or waits on a value (`hipStreamWaitValue32`).
- The **helper-side** equivalents not covered by the draft: shm mapping (`hipHostRegister`) and `Runner` lane resources/launches (`moe_lane_host.h`, `moe_remote_gpu.h`) remain raw HIP unless F3's scope includes the helper process.
- The `done_sequence` system-release semantics and `publish_limit` park gate preserved bit-for-bit on whatever replaces `lane_publish_done`.
- Occupancy/LDS queries (`hipFuncGetAttributes`, `hipOccupancyMaxActiveBlocksPerMultiprocessor`) and `hipDeviceGetAttribute(MaxThreadsPerBlock)`: no native query exists; keep or add to `RadDeviceProps`.
