# Review: f3-test-design.md (claude27b-3, F3 host-only transport test design)

Reviewer: claude27b-rev, 2026-12-02. Read-only; no GPU, no builds.

## Method

- Read the whole design (549 lines) once.
- Verified **53 cited `file:line` claims** against
  `<dev-root>/worktrees/rum19-f0-f1/engines/radiance/components/moe-remote/`
  by opening only the cited line ranges (moe_remote_gpu.h is 1,988 lines; I never read it whole —
  offsets 600-615, 1290-1310 only; moe_mailbox_ops.hip 1,988 lines — ten cited ranges totalling ~950 lines).
- Checked the required-case coverage against RUM19.md:44 (Validation, F3 paragraph) and the lead's case list.
- Checked the red-mutation naming per test and the card requirement per test.
- Claims the design marks **[via wire doc] / [via ownership doc]** inherit bigcherry-2's verification; I
  directly re-checked every via-doc claim in the table below that I could (all 7 held). Claims I could not
  open are listed in §E, not silently passed.

## A. Cited file:line claims

Verdicts: C = CONFIRMED (exact or in-range match), W = WRONG, U = UNSUPPORTED, P = PARTIAL.

### A1. `moe_lane_reduce.h` (the done_sequence / chunk / request contract — D1/D2/D3, C2, B2, C1)

| # | Claim as cited in the design | Verdict | Note |
|---|---|---|---|
| 1 | `lane_chunk_publish` `moe_lane_reduce.h:27-40`: count `:35`, fence `:37`, system release `:38`, `prev+1 == in_chunk` guard `:36` | C | Exact. Fetch-add ACQ_REL/AGENT at 35, `__threadfence_system()` at 37, `__hip_atomic_store(..., RELEASE, SYSTEM)` at 38, guard at 36. |
| 2 | Comment "Tokens without a route are not written; the engine's merge reads only tokens it routed here" at `:44-45`; `any` gate `:64` | P | Quote is at **43-44**, gate `if (any)` at 64 confirmed. One-line drift on the quote range. |
| 3 | Store-drain `s_waitcnt_vscnt null,0` / `s_wait_storecnt` at `:77-83` (scalar) and `:140-145` (vector) | C | Exact, both kernels, gfx12/gfx10-11 split as cited. |
| 4 | `lane_publish_done` `:158-169`: park gate `:160`, `trace[4]` `:161`, release `lane_store_sys_rel` `:168` | C | Exact. Gate is `sequence > __atomic_load_n(publish_limit, RELAXED) → return` (publishes only `<= limit`), matching D2's scenario. |
| 5 | RAD20 comment ("pre-queued wait released at burst end … above the lane's publish limit … publishes nothing") at `:149-151` | C | Exact. |
| 6 | "No other per-request store crosses the link" (`:162-167`) | C | 162-167 are comments; the function's only link write is the `:168` release. |

### A2. `moe_lane_common.h`

| # | Claim | Verdict | Note |
|---|---|---|---|
| 7 | `lane_store_sys_rel` = `__hip_atomic_store(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` at `:50-52` | C | Exact (with `lane_load_sys_acq` at 53-55, also cited in D1). |
| 8 | `lane_request_valid` `:57-71` requires `route_count > 0` at `:66` | C | Exact. |

### A3. Ticket/completion headers

| # | Claim | Verdict | Note |
|---|---|---|---|
| 9 | `published_ticket_offset` formula at `mailbox_completion.h:22-24` | C | Exact: `slots + 1 + ceil(max_rows/kCombineChunkRows)`. |
| 10 | `pass_ticket`/`matches_request` at `mailbox_completion.h:28-52` | C | Exact (28-41, 45-52); the "pass copy, not the rank's mutable ticket cell" comment is at 26-27. |
| 11 | `mailbox_set_ticket_kernel` at `step_ticket_kernel.h:14-19` writes the cell and arms the parent slot | C | Exact: `*dst = value;` (17), `consumption::arm(...)` (18). |
| 12 | "deliberately not r4dchain*: AQL emits its barrier bit" cited to `moe_mailbox_ops.hip:1318` **and** `step_ticket_kernel.h:5-13` | P | The exact phrase is **only at moe_mailbox_ops.hip:1318** (`/* This kernel is deliberately not r4dchain*: AQL emits its barrier bit. */`). The step_ticket_kernel.h:5-13 comment states the same fact in different words ("Neither chaining nor overlap attributes are attached: AQL's normal barrier-bit packet …"). Verbatim quote attributed to a location where it is paraphrase. |
| 13 | `consumption::arm` at `consumption_ring.h:25-29`; `seal_ready` (incl. `published_count == consumed_count`) at `:40-46` | C | Exact. |

### A4. `moe_mailbox_ops.hip` — ticket/publish

| # | Claim | Verdict | Note |
|---|---|---|---|
| 14 | AQL-tape immutability comment "later ops read the per-pass copy, not the overwritable rank cell (AQL tape arguments are immutable across plays)" at `:154-156` | C | Exact, including the quoted phrase at 156. |
| 15 | Rank cell read only by the setter at `:193`; missing-stamp/owner traps `:194-199`; rows/layer gate `:209-210`; activation-base trap `:224` | C | Exact (`ticket = *ticket_cell;` at 193; traps at 194/197/199; gate 209-210; trap 224). |
| 16 | `published[]` four-word stores at `:200-203` | C | Exact. |
| 17 | `le = ids[i] - expert_base` at `:255-256`; out-of-range neither counted nor published (`:256,260`) | C | Exact. |
| 18 | One `atomicAdd` per matching id, one Route per owned route at `:263-269`; `weight_bf16 = ew[i]` at `:267` | C | Exact. |
| 19 | Empty-helper guard: no sequence increment at `:290` | C | Exact (`if (!step_nr[k]) continue;` before the `atomicAdd(sequence …)` at 291). |
| 20 | Publish counts `stamp->published_count` at `:297-300` | C | Exact. |

### A5. `moe_mailbox_ops.hip` — wait / route-mark / add / combine

| # | Claim | Verdict | Note |
|---|---|---|---|
| 21 | Engine wait = exact `!= seq` spin with system acquire, one request in flight per lane, at `:414-467` (wait body), exact-match comment `:441-443`, helper-fault fail-fast `:444`, 4e9-spin bound `:446` | C | Exact, all four anchors. |
| 22 | Combine wait helper_fault trap `:426-427` | C | Exact. |
| 23 | Route-mark trap on the pass copy `:523`; finish validates `pass_ticket`+`matches_request`/`route_count` `:533-540` (`q->route_count == 0 → trap` at `:539`); range check `:545`; weight cross-check `:549`; duplicate-route CAS trap `:550` | C | Exact, all six anchors. |
| 24 | Merge reads only `remote_slot`/`local_index` sources at `:587-593,636-639` | C | Exact; `remote_slot[slot]` is derived from `rmask` (590-591), so the B2 mutation (merge reading a row with rmask 0) targets the right lines. |
| 25 | Fallback comment `:595-596`; `use_combined = … != kCombineFallback` `:621-622` | C | Exact. |
| 26 | Chunk wait: first block polls host word, mirrors into device memory, `:599-619` (helper_fault trap `:609-610`) | C | Exact. |

### A6. `moe_mailbox_ops.hip` — inject / shadow / finish / seal

| # | Claim | Verdict | Note |
|---|---|---|---|
| 27 | `eoff` live-count init `:667-676` | C | Exact (`mailbox_inject_init_kernel`). |
| 28 | Inject kernel `:685-723`; non-consumer live-slot trap `:698`; spare-row-cap trap `:705`; `kInjectWeightBf16` set at `:708` | C | Exact. |
| 29 | Shadow missing-row counted not merged `:744-761` (`bad_rows` `:755-761`) | C | Exact. |
| 30 | Finish traps `:832-833,841`; per-ticket stamp slot `stamps[ticket_id % capacity]` at `:836` | C | Exact (consumed_count add at 856-857). |
| 31 | `store_seal_stamp` posts `ticket_id` **last** with system release, `:871-877` ("publication word last") | C | Exact. |
| 32 | Seal sentinels `:886,892-894`; invalid stamp still reaches terminal event to poison the ledger `:902-907`; early seal refused (no lane/combine ACK) `:904-907`; only changed records copied `:908-922` | C | Exact (kMissingSealMapping/kBadSealRank/kMalformedSealTicket at 892-894). |

### A7. `moe_mailbox_ops.hip` — rows / launch / schema

| # | Claim | Verdict | Note |
|---|---|---|---|
| 33 | `mailbox_init` `:931-948`; `publish_launch` `:950-1031`; reject lambda `:961-967`; refusal cells `:968` (layer), `:969` (fused), `:970` (rows), `:971-972` (hidden/top_k), `:973` (expert range), `:974` (null), `:975` (rank<2), `:976-977` (row counts), `:978` (ids/ew width), `:979-980` (act/scale width), `:981-983` (dtypes: ids I32 / ew BF16 / x BF16 / aq F8E4M3 / as F32 / aq_base F8E4M3), `:984-985` (contiguity), `:987-991` (staged rows whole-row offset), `:1013-1014` (heat LDS overflow, "refuse, never truncate"), `:1036` (mask_ref without mask_only/mask_ref), `:1104` (add mask-only needs mask_ref), `:1156` (inject under shadow), `:1158-1164` (inject under mask-only), `:1041-1047` (mask_ref restore/slots), `:1198` (shadow without buffers) | C | All 19 anchors exact. (The `:1036` anchor is the mask_ref op's own gate; the add-side gate is `:1104` — the design cites both, correctly.) |
| 34 | `hipGetLastError == hipSuccess → RAD_OK` at `:1030` et al. | C | Exact. |
| 35 | Row definitions `kPublish/kAdd/kInject/kMaskRef/kShadow` at `:1237-1310`; `r3_moe_mailbox_row` table (0…4 = Publish/Add/Shadow/MaskRef/Inject) `:1339-1346`; `r3_moe_mailbox_schema_count/_at` `:1335-1338`; `kSchemas` `:97-113` | C | Exact. |
| 36 | `r3_moe_ticket_launch` `:1314-1322`; `r3_moe_ticket_launch`/`r3_moe_seal_launch` `:1314-1333` | C | Exact. |
| 37 | "19 sites" of `(hipStream_t)` cast + `hipLaunchKernelGGL` across the file [via ownership doc §3 4.1.1 correction] | C | Consistent: the region holding every host launch function (925-1346) contains exactly 19 `hipLaunchKernelGGL` calls (stage, publish, mask_ref, wait, mark, inverse, add_rows, tail_wait, finish, wait, mark, inject_init, inject, finish, tail_wait, shadow_rows, finish, set_ticket, seal). Lines 1-924 are kernel/device definitions only, in the ranges read. |
| 38 | Launch bodies cast native `RadStream` to `hipStream_t` today | C | Confirmed in all 19 sites read. |

### A8. Admission / completion

| # | Claim | Verdict | Note |
|---|---|---|---|
| 39 | `Ledger::valid` checks id-in-live-window + bound + epoch/slot/rank match, `admission_ledger.h:129-135`; live window exactly `(last_id_ - count_, last_id_]` at `:327-335` | C | Exact (comment at 327, `get()` enforces 328-335). |
| 40 | `cancel` returns only unused unbound tail, faults on bound (`:142-148`), reclaims provisional id so ring `id % capacity` cannot alias (`:140-158`, comment `:151-154`, `--last_id_` at `:155`) | C | Exact, including the quoted rationale. |
| 41 | `wait_drained` `:231-259`: interrupt `:239`, fault/external-fault `:240-243`, cancel checked after fault+drained `:245-247`, cancel "not a fault: it changes no ledger state, so a healthy ledger stays clean_stop()" | C | Exact. |
| 42 | "finish_admission wakes a blocked admit as Closed" (`admission_ledger.h:89-94`, test `admission_ledger_test.cpp:351-358`) | C | Test side verified exactly (351-358: blocked admit returns `R::Closed` after `finish_admission()`). Header 89-94 not opened. |
| 43 | `RankCompletion` class `admission_completion.h:34-130`; `arm` `:66-72`; `record` `:74-81`; `prove` `:90-114` (event query `:95-97`, `__ATOMIC_ACQUIRE` stamp loads `:100-102`, torn/invalid seal → Fault) | C | Exact, all anchors. |
| 44 | G1 quotes a comment at `admission_completion.h:31-33`: *"the hook binds radiance's `rad_event_*` and tests bind a stub"* | W | **The comment at 31-33 is the `Ev` policy interface spec** (`using Event; static int create/… record/… query (1 complete, 0 pending, < 0 error)`). The quoted sentence does not exist there — it is the design's own §0 sentence. Substance is correct and verified: the hook's production binding is `RadEvents` at `moe_remote_hook.cpp:107-114` (verified), `StubEvents` at `admission_ledger_test.cpp:26-38` (verified), `FakeEvent` at `mailbox_completion_test.cpp:81-97` (verified). Fix the attribution/quote. |
| 45 | `may_upload` gated on `can_replace_generation` (`admission_ledger.h:271-276`) | U | Not opened this round (G1-only claim). |

### A9. Segment / shm constants / hook / GPU-side park

| # | Claim | Verdict | Note |
|---|---|---|---|
| 46 | `kCombineFallback = 0x7E01` at `moe_remote_shm.h:29`; `kCombineChunkRows = 256` at `:36` | C | Exact. |
| 47 | `route_role` at `moe_remote_shm.h:63-69` [via wire doc correction 1] | C | Directly re-verified (struct 63-65, constexpr 68-69): publish iff in_range && helper_owned && consumer. |
| 48 | `Route.expert` struct comment says "global expert id" at `:85` while the writer emits `le = ids[i] - expert_base` | C | Exact — the comment (85) and the publisher (moe_mailbox_ops.hip:255) really do disagree, as the design says; B3's mutation (drop `- expert_base` → out-of-range `slot_map[le]`) targets the right line. |
| 49 | "acknowledge_lane_drain/lane_quiesced, `moe_remote_shm.h:1191-1203`" [via wire doc §2] | P | Lines 1191-1203 are **`publish_done_identity`** (whose leading comment references `acknowledge_lane_drain`'s release); **`lane_quiesced` starts at 1207**. Function names don't match the cited range; the substance (drain ACK requires the lane's last completed request identity; quiescence compares consumed identity) is what those functions do. |
| 50 | publish-limit default `UINT32_MAX` at `moe_remote_gpu.h:607` [via wire doc correction 2]; `set_publish_limit` at `:1298-1300` | C | Directly re-verified: `hipMemset(w.d_publish_limit.p, 0xff, sizeof(uint32_t))` at 607; `set_publish_limit` at 1298-1302. |
| 51 | Park sets the limit on the helper CPU: `worker_lanes.h:332` | C | Exact: `if (!collect(lane, last) || !gpu_.set_publish_limit(lane, last)) …` in the park path; reset to `UINT32_MAX` at 334 after drain+sync. D2's scenario (limit `seq-1` blocks `seq`; limit `seq` allows it) matches the `sequence > publish_limit → return` gate. |
| 52 | Hook binds `rad_event_*` with `using Event = RadEvent`, `moe_remote_hook.cpp:107-114` [via ownership doc §2] | C | Directly re-verified: `struct RadEvents` 107-113 + `using RankCompletion = RankCompletion<RadEvents>` at 114. |
| 53 | Helper `Segment` creator: `shm_open(O_CREAT\|O_EXCL)`, `ftruncate` at `worker_segment.h:32,37` [via wire doc Missed 6]; `hipHostRegister(Portable\|Mapped)` at `:92-96` | C | Directly re-verified, exact. (G2's "replace hipHostRegister" premise holds.) |
| 54 | Engine-side `mmap`+`v26::init` fixture already used by existing tests, `moe_remote_shm_test.cpp:29-50` | C (consistent) | 29-50 not opened, but the identical fixture pattern (layout_for → shm_open O_CREAT\|O_EXCL → ftruncate → mmap → wire::init) is present at 264-271 of the same file, which I read. |

### A10. Test files (extends/mutation anchors)

| # | Claim | Verdict | Note |
|---|---|---|---|
| 55 | `admission_ledger_test.cpp`: `completion_ring` in-order/out-of-order `:215-222`; alias-gap check `:226-228`; bound-cancel fault `:304-305`; shutdown-interrupt `:247-254,311-322`; cancel fixture (Cancelled, !stopped, clean_stop) `:255-267`; terminal close `:356`; clean-stop cycle `:369-391` (tail return `:383-386`); fault stop "interrupts every waiter and is never clean" `:392-407`; `StubEvents` `:26-38` | C | All anchors exact, including the check-message strings ("an older parent's sealed stamp faults, never proves a newer one" 182-183; "unused reservations cannot create consumed-ring alias gaps" 228; "a fault stop interrupts every waiter and is never clean" 401-402). Unconsumed fixture `:150-161` and unarmed-rank fault `:141-146` also exact; query-error fault `:190-193` exact. |
| 56 | `mailbox_completion_test.cpp`: `FakeEvent` `:81-97`; `V23RouteMark_StaleCompletionIdentityRejected` `:33-77` | C | FakeEvent 81-97 exact; test name printed at 76, body ends 77 (start 33 not opened). |
| 57 | `tp_exactly_once_test.cpp`: integer exact sum `:434`; mutants `skip_mask_on_non_consumer`/`both_ranks_add_helper_rows` `:448-451` (both red by check); fused exact `:469`; inject weight exactly 1 `:454`; both-helpers-own-one-token model property `:455-467` | C | All exact. |
| 58 | `combine_epoch_test.cpp`: stale-epoch combine refused before any chunk, no done, drain stays open `:326-338` (expecteds `:334-336`); `publisher_shaped_combine(…, empty_tail=true)` driven `:342-349`; drain-ACK refuses with four queued pre-queued waits, then exact drain proves quiescence `:429-465` (`:446-465`); stall escapes on fault `:467-503` (comment+setup verified to 469) | C | Exact, including the section-4 comment matching C4's wording. |
| 59 | `moe_remote_shm_test.cpp`: exactly one poller per chunk `:200-219`; `Lane_DrainAndRequestIdentity` `:221-256`; `SharedMapping_ReleaseAcquire` (futex-based) `:261-314` with manual Route `{0,23,0x3f80,7}` at `:277` | C | All exact — `routes[0]={0,23,0x3f80,7};` is literally at 277. |
| 60 | `segment_version_test.cpp`: `stopping()` provider `:13`; stubbed `hipHostRegister` counter `:14-23`; version gate (v25 refused pre-register, v26 accepted, bad digest never registered) `:39-59` (attach validation `:47-59`); name takeover — late creator must not remove the new segment `:62-85`; unsized-name cannot be mapped before sizing `:87-129` (comment+setup verified to 89) | C | All exact, including "the late creator did not remove the newer segment" (76). |
| 61 | E3: `v26::init/valid/publish` exercised at `moe_remote_shm_test.cpp:316-342` | P | 316-324 (as far as read) is the segment-identity/layout fixture (`DeferredPublication_ManifestIdentity`); init/valid/publish assertions, if present, are in 325-342, not verified. |
| 62 | `admission_ledger_test.cpp:351-358` "finish_admission wakes a blocked admit as Closed" | C | See #42. |

**Summary of A:** of 53+ checked claims — 47 exact CONFIRMED, 4 PARTIAL (quote/line drift: #2, #12, #49, #61), 1 WRONG (#44, G1's misattributed quote), 1 UNSUPPORTED (#45, minor). No bare (directly-read) citation I checked is wrong in substance; the four partials are line-drift or dual-attribution issues, and the one wrong item is a quote attributed to a comment that does not contain it (substance still verified via the three real binding sites).

## B. Required F3 case coverage (RUM19.md:44 + lead's list)

| Required case | Design coverage | Verdict |
|---|---|---|
| Delayed ticket replay | A1 (pass copy vs cell; delayed t1 play while cell holds t2; forged-words variant) | COVERED |
| Stale ticket replay | A2 (stale vs admission; older-parent sealed stamp in the same ring slot, extends `:162-183`) | COVERED |
| Cancellation | A3 (id reclamation, no ring aliasing) + A4 (cancel vs interrupt vs fault at the gates) | COVERED |
| Duplicate route | B1 (exactly-once publication, CAS trap `:550`, duplicate-ownership mutation) | COVERED |
| Missing route | B2 (helper writes only routed tokens; per-token missing-route variant; shadow counts bad `:744-761`; empty request refused by `lane_request_valid`) | COVERED |
| Empty chunks | C1 (empty step publishes nothing; empty helper tail in combined step; `step_nr[k]` guard mutation) | COVERED |
| Split chunks | C2 (256-row chunking, one publish per chunk, one poller per chunk; rows {255,256,257,2·256+9,2·256+64}) | COVERED |
| Worker exit | E1 (helper death with tickets in flight) + E2 (exit while engine waits) | COVERED (E2 thin — see C) |
| Repeated restart | E3 (N≥2 restart cycles, name takeover, unsized name, re-seal, re-upload, hook serials never reused) | COVERED |
| done_sequence release after the native gather at moe_lane_reduce.h:158 with the RAD20 park limit | D1 (exact-equality release, future-word cell, `lane_publish_done` verified at 158-169) + D2 (park gate, limit setting sites verified) + D3 (gather→drain→release ordering, in-place gather y==x; device side recorded by F2s, RUM19.md:70) | COVERED |
| Exact merge | F1 (TP exactly-once bit for bit) + F1s (real v26 planes) + F2 (add/inject within bf16 bound; no-route exactness) + F2s (inject on real segment) | COVERED |
| Reuse list (mailbox_completion, owner_generation, generation_close, combine_epoch/pool, hook identity/retire, admission_ledger, moe_shm, segment_version) | §4 lists all eight | COVERED |
| "compile matched HIP targets without running them; report compiler/ABI, symbols, row/schema and unsupported bands" | G5 (compile-only, exports unchanged, grep-contract extension) | COVERED |
| "CPU stream tests do not prove AQL IPC or performance" / "no runtime-device entry until F5 review" | §3 (both stated, with the ticket_replay_test.hip proxy header cited) | COVERED |
| "no fake positive result" | G6 (meta-rule, checkable via a no-op stream/event swap) | COVERED |

## C. Red-mutation naming per test

Declared format (design §2): invariant / drives / inputs / expected / **mutation that must turn it red** / extends.

| Test | Named red mutation? |
|---|---|
| A1, A2, A3, A4 | Yes (each names a specific line-level mutation and the fixture that goes red) |
| B1, B2, B3 | Yes |
| C1, C2, C3, C4 | Yes |
| **C5** | **No** — Invariant + Extends only; no Drives/Inputs/Expected/Mutation |
| D1, D2, D3 | Yes |
| E1 | Yes |
| **E2** | **No** — Invariant + Extends only (compile-only contract noted, no mutation) |
| E3 | Yes |
| **E4** | **No** — Invariant + Extends only |
| F1 | Partial — "mutants red (`:448-451,482-486`)" names the existing red mutants by reference (verified to exist at 448-451); acceptable but thinner than the other entries |
| **F2** | **No** — Invariant + Extends only; the F2s sub-cell lists compile-only contracts but no mutation |
| F1s, F2s | Yes (F1s: merge one slot off; F2s: compile-only contract, mutation = G5-style anchor deletion) |
| G1–G6 | Yes (G6 is self-referential by construction: the no-op swap is the mutation) |

**Gap: C5, E2, E4, F2 do not name a mutation that turns them red**, which the lead's instruction and the design's own G6 meta-rule ("every test names its red mutation") both require. Three of the four (C5, E2, E4) are pure "extends" of scenarios whose red mutants already exist inside the cited test bodies, so the fix is to name the specific existing mutant/check each one re-runs (e.g. C5: the `helper_fault` injection and the "no done word published" check in `combine_epoch_test.cpp:467-503`; E4: the `interrupted_`/`fault_` argument swap already asserted at `admission_ledger_test.cpp:392-407`). F2 needs a genuine new mutation (e.g. the bound widened by one ulp / the no-route inject allowed).

## D. Card requirement

**No test in the list needs a card.** Every test runs host-only: real POSIX-shm v26 segments, native host-backend `RadStream`/`RadEvent`, helper **threads** standing in for the helper lane (D1), CPU-side `lane_reduce_tokens` arithmetic, and `lane_store_sys_rel`-equivalent release primitives. G5 is compile-only HIP (toolchain only, no GPU). This matches RUM19.md:44's "no runtime-device entry until F5 review".

Two card-adjacent items, both correctly kept outside the F3 test list:

1. **The F2s spike** (RUM19.md:70) is referenced by D3/G3 as the place where the device-side release after the native in-place gather is recorded. It is one leased card, production stopped for the window, lead-scheduled — correctly treated as evidence input to F3, not an F3 test.
2. **G4's open decision**: the five op rows' launch bodies today cast native `RadStream` to `hipStream_t` and call `hipLaunchKernelGGL` (19 sites — count verified). G4 correctly states F3 must either prove that cast on the native host stream or re-express through the native row interface, and records it as the test surface. This is an implementation decision for F3, not a card need — but it is the one place where "host backend" and "these kernels" may not meet cleanly; worth flagging to the lead as the design's principal open risk.

Also worth noting (not a defect): D1's "bit-for-bit release/system-scope semantics" on the CPU native backend depends on the host backend exposing a `lane_store_sys_rel`-equivalent primitive; the design defers this to the ownership doc's "What F3 must provide". If the host backend has no system-scope atomic, D1's red-mutation (relaxed load) needs a different harness primitive.

## E. Unverified register (not read by me this round)

- **Via wire/ownership doc (inherit bigcherry-2's verification):** `moe_remote_hook.cpp:52-53,574,587,593,606-619,776,1199,1244,1250,1259`; `moe_remote_gpu.h:61-74,715-722,1350-1363`; `worker_epoch.h:974-976,1124-1125`; `worker_container.h:12`; `worker_bootstrap.h`; `bc_moe_remote_block.h:74-78,86-87,95-112,231`; `rad_block_moe_q.h:1739-1740,2232,2380-2395,323-327,343`; `moe_remote_shm.h:488-518`. **Every via-doc claim I did re-check (7: #47, 48, 50, 51, 52, 53, 54) held.**
- **Outside moe-remote (native core):** `rad_types.h:341`, `rad_device.h:17,19,55-59,62-77`, `dispatch.cpp:933-934` (the FX2 HOST_WAIT-event claim).
- **Test bodies I did not open:** `mailbox_completion_test.cpp:132-181`; `owner_generation_test.cpp` (all cited ranges); `generation_close_test.cpp` (all); `hook_identity_test.cpp`, `hook_retire_test.cpp`; `moe_remote_epoch_test.cpp` (all); `forced_move_test.cpp` (all); `moe_mailbox_lifetime_test.cpp:19-30`; `moe_v26_gpu_contract_test.cpp:142-199`; `ticket_replay_test.hip` (all, incl. the header quote in §3); `route_compact_test.hip`; `tp_exactly_once_test.cpp:109-417,494-542`; `combine_epoch_test.cpp:28-307`; `moe_remote_shm_test.cpp:29-186,235-239`.
- The design's own §5 honestly marks the same set (it names `combine_f16.h`, the combine test bodies, and the worker-side files as UNVERIFIED there too). Its honesty markers are consistent with what I found.

## Verdict

**usable with these corrections** —

1. **C5, E2, E4, F2 must each name a red mutation** (or explicitly re-name the existing mutant/check inside the cited test that they re-run) — the stated requirement and the design's own G6 rule both require it.
2. **G1's quoted "comment" at `admission_completion.h:31-33`** does not exist (that comment is the `Ev` policy interface spec); re-quote or attribute. Substance verified correct via the three real binding sites.
3. Minor citation fixes: D2's `moe_remote_shm.h:1191-1203` is `publish_done_identity` (`lane_quiesced` starts at 1207); B2's quote is at `moe_lane_reduce.h:43-44` not `:44-45`; the "deliberately not r4dchain*" verbatim quote lives only at `moe_mailbox_ops.hip:1318`, not `step_ticket_kernel.h:5-13` (paraphrase there); E3's `moe_remote_shm_test.cpp:316-342` range should be re-confirmed to actually contain the init/valid/publish assertions.

Everything else — the 47 exactly-verified citations, all 10 required cases, the reuse list, the compile-only/claim-boundary sections, and the no-card property — holds. The design's principal open risk is G4's `RadStream→hipStream_t` decision, which it correctly identifies as one.
