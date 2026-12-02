# RUM19 F3 — host-only (no card) red/green test list for the native-context transport, v2

Author: F3 transport analysis, 2026-12-03. Read-only analysis; nothing edited or run.
Revises `lib/f3-test-design.md` (v1, 2026-12-02), applying:
- the independent review `lib/review-f3-test-design.md` (first independent review, 2026-12-02): the 4 PARTIAL and 1 WRONG
  citation items are fixed (§2 notes where), and C5, E2, E4, F2 now each name an explicit red mutation (review §C);
- the facts established by 2026-12-03 (lead RESUME): F1 slice 1 shipped as patch **rad0091**, F2 done at host level
  (**execute_container_batch**), and the F2s-recorded facts — native stream/event behaviour, the in-place gather
  (y==x), the `done_sequence` release after the native gather (`lane_publish_done`, `moe_lane_reduce.h:158`) and the
  RAD20 park limit.

Companion evidence: `f3/f3-wire-verified.md`, `f3/f3-ownership-verified.md` (read-only verification notes; cited "wire doc" /
"ownership doc"), `lib/review-f3-test-design.md` (first independent review; cited "review"), `f3-test-catalogue.md` (an earlier catalogue,
IN PROGRESS — cross-reference only, not relied on).

## 0. Scope, proof rules, what is established

Plan requirement (RUM19.md:44, quoted in v1, unchanged): F3 *reuses* the eight named test suites; *adds actual CPU
native context transport red/green tests, no fake positive result*; *replays* delayed/stale ticket, cancellation,
duplicate/missing route, empty/split chunks, worker exit and repeated restart; *compiles matched HIP targets without
running them; reports compiler/ABI, symbols, row/schema and unsupported bands*; *"CPU stream tests do not prove AQL IPC
or performance";* *no runtime-device entry until F5 review*.

### 0.1 Established facts (2026-12-03)

| Fact | State | Source (verified this session unless noted) |
|---|---|---|
| F1 slice 1 (bare BF16 external-route arm, host) | shipped as patch **rad0091_f1_native_routed_test** | `engines/radiance/patches/rad0091_f1_native_routed_test/` in the main checkout: `patch.toml` (`state="untested"`, `kind="diagnostic"`, `order=91`, `plan-ids=["RUM19"]`, `requires=[]`); `README.md` (host-only proof from external route ids/weights against an independent oracle; "Experimental and GPU-unqualified; selected only by the f1-native-routed experiment, in no production set"; libref is the strict bit-exact gate with eight mutations that must fail, libavx non-gating; run recipe `RAD_WITH_HIP=OFF`, `RAD_TEST_STRICT=1`, masked devices, `F1_PROVIDER=libref\|libavx`) |
| rad0091 test payload structure | `f1_native_routed_test.cpp.src`: `F1_MUTATE` env :50, `F1_PROVIDER` env :55, oracle tables :108/:240-270, "Completely independent scalar C++ BF16 MoE oracle, not a product executor" :317-341, `main` :609 (grep this session) | patch dir above; header comment :3 "No helper executor or GPU backend is involved" |
| rad0091 does NOT cover | "Mixed expert classes, local-versus-helper result slots, the quantised routed arm and device execution" (README Outcome) | moved by RUM19.md:70(1): "F1 part C (quantised routed host issue …) and the mixed-class and local-versus-helper result-slot cells move to part C and **F3**" → F3 scope item **F1c** below |
| F2 done at host level | shared core `execute_container_batch` (selected load, startup, refill converge on one RelayoutPool + sweep), checked preflight, explicit refill clip | F2 work tree `codex-f2w/src/core/engine_bringup.cpp`: `plan_container_weight` :4508, `execute_container_batch` :4567-4597 (comment :4563-4566 "Existing engine tiers still own readiness; selected host batches publish only after this returns success and the caller has committed all destinations"; `before_writes`/`after_writes` params :4571-4573; `pool.reserve`/`arrived` :4589-4590), `materialize_selected_container` :4603 (private bounded bytes :4599-4601, cancel check :4610, destination-interval overlap check :4639-4641, `container_plan_preflight` :4653), selected call :4710 (plan :4694), startup call :5035 (plan :5011), refill call :5203 (plan :5151); report `codex-f2w/f2-fixes-report.md` "F2 final status" :77-83, no cancellation between copies :9/:83; `f1_native_routed_test` rerun there: exit 0, 4 cases, 240 checks (:63) |
| done_sequence release after the native gather; RAD20 park limit; in-place gather y==x | established per lead RESUME 2026-12-03 (recorded by F2s, RUM19.md:70(2)) | code anchors read directly (v1 §2 D1-D3); the F2s **evidence document was not found** under `docs/evidence/` (the `2026-12-02-rum19-f0-f1` dir holds only the F0/F1 README, whose "Completion hand-off" paragraph states the same requirement) — evidence location **UNVERIFIED** |

### 0.2 What counts as proof (v1, tightened)

"Actual CPU native context" = the native `RadStream`/`RadEvent` (both `void*` typedefs, `rad_types.h:341`,
`rad_device.h:17` [ownership doc §1]) from the host backend, real POSIX-shm v26 segments, and the real production
machinery (`admission::Ledger`, `RankCompletion`, `owner_generation`, `epoch::Controller`, `LiveHook`). The event API
is a policy: the `Ev` interface spec is `admission_completion.h:31-33`; the policy statement is the file header
comment `admission_completion.h:3-6` ("Card-free; the event API is a policy so the hook binds radiance's
`rad_event_*` and tests bind a stub"); the three real binding sites are `RadEvents` at `moe_remote_hook.cpp:107-114`
[review-reverified], `StubEvents` at `admission_ledger_test.cpp:26-38` [review-reverified] and `FakeEvent` at
`mailbox_completion_test.cpp:81-97` [review-reverified]. **The F3 delta: new tests bind the real native
stream/event/alloc objects, never stubs** — G6 makes that checkable. The rad0091 run recipe (masked devices,
`RAD_WITH_HIP=OFF`, `RAD_TEST_STRICT=1`) is the host-only harness pattern F3 reuses.

What CPU tests cannot prove (and must not claim): AQL IPC, performance, and any `__builtin_trap` device behaviour
(stays in the compile-only matched HIP targets, G5). `done_sequence` cannot be replaced by a native event — a
mapped-memory word acquired inside an engine kernel, one request in flight per lane (ownership doc "What F3 must
provide"; wire doc Missed 3). **No test in this list needs a card** (review §D): helper lanes are host **threads**,
the release is a host atomic on the mapped segment, G5 is toolchain-only. Two card-adjacent items stay outside the
list, as in v1: the F2s spike (now done; evidence location UNVERIFIED per §0.1) and the G4 `RadStream→hipStream_t`
decision, which the review (its §D.2) confirms as the design's principal open risk.

Citation convention: `R` = `engines/radiance/components/moe-remote/` in the composed tree
`<dev-root>/worktrees/rum19-f0-f1/`. Lines read directly this session or in
the v1 session are cited bare; `[via wire doc]` / `[via ownership doc]` = the verification notes verified; `[review-reverified]`
= the first review re-checked against source (review §A); `UNVERIFIED` = not read by either.

## 1. Shared fixtures (F3 harness)

- **FX1 — real v26 segment.** Helper-side creator `Segment::open` (`shm_open(O_CREAT|O_EXCL)`, `ftruncate`;
  `worker_segment.h:32,37` [via wire doc Missed 6; review #53]) or the engine-side `mmap`+`v26::init` fixture the
  existing tests use (`moe_remote_shm_test.cpp:29-50`; the identical pattern is at `:322-341`, read this session).
  In F3 the segment must additionally be device-visible on both sides through the native host-mapped path
  (`RAD_MEM_HOST_MAPPED` + `rad_dev_host_ptr`, `rad_device.h:19,55-59` [ownership doc §1/§3]), **replacing**
  `hipHostRegister(Portable|Mapped)` (helper `worker_segment.h:92-96` [review #53]; engine
  `moe_remote_hook.cpp:1199` [via wire doc Missed 1]). IPC (cross-process) words: Header/LaneSignal/Request/Route/
  activation slots/result+combine planes/PlacementControl (wire doc Missed 1); engine-local: StepTicket cell +
  ticket_id, ConsumptionStamp ring, published scratch, owner bitmap/binding.
- **FX2 — real native stream + events.** Host-backend `RadStream`/`RadEvent`; `rad_event_create` has no flags in the
  public ABI — the owner-generation upload needs the HOST_WAIT variant (`dispatch.cpp:933` vs `_local` `:934`
  [ownership doc §1/§5]). Harness recipe: rad0091 (masked devices, `RAD_WITH_HIP=OFF`, `RAD_TEST_STRICT=1`).
- **FX3 — real admission.** `Ledger` (`admission_ledger.h:28-371`) + `RankCompletion<RadEvents>`
  (`admission_completion.h:34-130`), the production binding the hook uses (`moe_remote_hook.cpp:107-114`
  [review-reverified]). Verified method anchors this session: `bind` :122, `cancel` :140, `poll` :176,
  `all_ranks_consumed` :222, `wait_drained` :231, `can_replace_generation` :271; `try_admit` :100-103 (v1-session
  read, adjacent anchors review-confirmed).
- **FX4 — real owner machinery.** `build_bitmap`/`may_upload`/`r3_moe_select_owner_bitmap` (`owner_generation.h`;
  `owner_generation_test.cpp:19-40` — UNVERIFIED body, v1 §6).
- **FX5 — real placement epoch.** `r3::epoch::Controller`/participants/transport (`worker_epoch.h`;
  `combine_epoch_test.cpp:477-499`, `forced_move_test.cpp:259-357`).
- **FX6 — real hook.** `LiveHook` (`hook_identity.h`; `hook_identity_test.cpp:13`).
- **FX7 — include-order constraint.** `worker_combine.h` is not self-contained: it needs `stopping()` from
  `worker_container.h:12` (ownership doc §2, Missed 3), supplied as in `combine_epoch_test.cpp:17` and
  `segment_version_test.cpp:13`.

## 2. Red/green test list

Format per test: **invariant / drives (file:line) / inputs / expected / mutation that must turn it red / extends**.
v2 changes are noted inline as `[v2]`.

### A. Ticket, arm, immutable pass copy — delayed/stale replay and cancellation

**A1 — Delayed ticket replay: the pass copy, not the cell.**
- Invariant: publish copies the ticket once into the immutable pass copy (`published[]` at `published_ticket_offset`,
  `mailbox_completion.h:22-24` [review #9]; stores `moe_mailbox_ops.hip:200-203` [review #16]), and every later op
  validates against that per-pass copy — "AQL tape arguments are immutable across plays"
  (`moe_mailbox_ops.hip:154-156` [review #14]). The overwritable rank cell is read only by the setter
  (`moe_mailbox_ops.hip:193` [review #15]). A delayed/stale play (cell already holds the next ticket) sees only its
  own ticket, or is rejected.
- Drives: `mailbox_set_ticket_kernel` (`step_ticket_kernel.h:14-19` [review #11]: cell write :17,
  `consumption::arm` :18) via `r3_moe_ticket_launch` (`moe_mailbox_ops.hip:1314-1322` [review #36]);
  `pass_ticket`/`matches_request` (`mailbox_completion.h:28-52` [review #10]); the route-mark trap on the copy
  (`moe_mailbox_ops.hip:523` [review #23]) and finish trap (`:832-833` [review #30]) — compile-only. Ticket cell +
  stamps are native device allocations (published scratch `hipMalloc` `moe_remote_hook.cpp:1259` [via ownership doc
  §2] → F3: native device alloc or Ctx arena with stable pointers). [v2] The "deliberately not r4dchain*: AQL emits
  its barrier bit" phrase is verbatim **only at `moe_mailbox_ops.hip:1318`** [review #12]; `step_ticket_kernel.h:5-13`
  states the same fact in different words ("Neither chaining nor overlap attributes are attached: AQL's normal
  barrier-bit packet …") — attributed here as paraphrase.
- Inputs: ledger capacity C; admit and bind t1 (`bind` `admission_ledger.h:122`); `ticket_launch(t1)`; one pass
  (publish counts `stamp->published_count`, `moe_mailbox_ops.hip:297-300` [review #20]); `ticket_launch(t2)` (cell now
  holds t2); then the delayed/stale play of t1: finish validates `pass_ticket` from the pass copy (t1) and
  `matches_request` against the t1 Request (`moe_mailbox_ops.hip:538-540` [review #23]).
- Expected: the t1 play counts only into `stamps[t1 % capacity]` (`moe_mailbox_ops.hip:836` [review #30]); the forged
  variant — t2's words in the t1 play's `published[]` window — fails `pass_ticket`/`matches_request` (predicate false
  on CPU; `__builtin_trap` on device).
- Mutation → red: route-mark/finish reads `*ticket_cell` instead of the pass copy (the stated reason for the copy,
  `moe_mailbox_ops.hip:154-156`) — the replay sees t2 and the identity must mismatch; or publish counts into a slot
  other than `ticket_id % capacity` (`moe_mailbox_ops.hip:195` [review #15]).
- Extends: `mailbox_completion_test.cpp` `V23RouteMark_StaleCompletionIdentityRejected` (:33-77 [review #56]) and
  `V23Consumption_AllRanksWaitForLastTicketSeal` (:182-235); `ticket_replay_test.hip` (whole, 1-242) is the GPU proxy
  (32 plays, negative control; header comment :1-12 — body UNVERIFIED per v1 §6) — F3 re-drives the same protocol on
  the native host stream and keeps the HIP target compile-only.

**A2 — Stale ticket against the admission.**
- Invariant: a ticket proves only what the ledger admitted: id inside the live window `(last_id_ - count_, last_id_]`
  (`admission_ledger.h:327-335` [review #39]), bound, and epoch/slot/rank all matching (`valid()`,
  `admission_ledger.h:129-135` [review #39]); an unretired older parent blocks the younger (ordered retirement via
  `poll`, `admission_ledger.h:176`).
- Drives: `Ledger::try_admit/bind/poll` (`admission_ledger.h:100-122,176`); `RankCompletion::prove`
  (`admission_completion.h:90-114` [review #43]) with a real `RadEvent`.
- Inputs: admit a; admit run-ahead b; host-complete b first; prove b's ranks out of order relative to a; then an
  older parent's sealed stamp arriving in the same ring slot.
- Expected: no out-of-order retirement (`admission_ledger_test.cpp:215-222` [review #55]); the stale sealed stamp
  faults and never proves the newer one (`admission_ledger_test.cpp:162-183` [review #55, incl. the check string
  "an older parent's sealed stamp faults, never proves a newer one"]).
- Mutation → red: `seal_ready` drops `published_count == consumed_count` (`consumption_ring.h:40-46` [review #13]) →
  the unconsumed-request fixture (`admission_ledger_test.cpp:150-161` [review #55]) goes red; prove accepts an unarmed
  rank → `admission_ledger_test.cpp:141-146` goes red.
- Extends: `admission_ledger_test.cpp` `completion_ring` (:82-197) — F3 re-runs it with `RadEvents` in place of
  `StubEvents` (:26-38 [review #55]).

**A3 — Cancellation reclaims the provisional id (no ring aliasing).**
- Invariant: `cancel` returns only an unused, unbound tail reservation and decrements `last_id_` so outstanding IDs
  stay consecutive — the fixed ring `ticket_id % capacity` must not alias two simultaneously admitted parents
  (`admission_ledger.h:140-158` [review #40]: bound-cancel fault :142-148, comment :151-154, `--last_id_` :155).
- Drives: `Ledger::cancel` (`admission_ledger.h:140`), `try_admit`/`bind` (:100-122).
- Inputs: capacity 2; admit+bind+complete a; admit unbound b; `cancel(b)`; admit c.
- Expected: `c.ticket_id == b.ticket_id` (no gap, "unused reservations cannot create consumed-ring alias gaps",
  `admission_ledger_test.cpp:226-228` [review #55]); cancelling a bound admission faults the ledger and returns false
  (`admission_ledger.h:142-148`; `admission_ledger_test.cpp:304-305` [review #55]).
- Mutation → red: `cancel` without `--last_id_` (`admission_ledger.h:155`) → the alias check (:226-228) goes red;
  cancel of a bound entry returning true → :304-305 goes red.
- Extends: `admission_ledger_test.cpp` :223-229, :304-305, :356 (terminal close), :383-386 (clean stop).

**A4 — Cancel vs interrupt vs fault at the gates.**
- Invariant: an owner-close cancel ends the drain wait as `Cancelled` without touching ledger state — "not a fault:
  it changes no ledger state, so a healthy ledger stays `clean_stop()`" (`admission_ledger.h:231-259` [review #41]:
  interrupt :239, fault/external-fault :240-243, cancel after fault+drained :245-247); `finish_admission` wakes a
  blocked admit as `Closed` (`admission_ledger_test.cpp:351-358` [review #42/#62]; header `:89-94` — header range
  not opened by the review).
- Drives: `Ledger::wait_drained/admit/finish_admission` (`admission_ledger.h:231,89-121`),
  `generation_close::close_generation`/`await_drain` (`generation_close.h`; `generation_close_test.cpp:94-113`).
- Inputs: a blocked admit at the closed gate; a pending ticket with cancel raised; a fault; an interrupt.
- Expected: `Cancelled` + `!stopped()` + `clean_stop()` (`generation_close_test.cpp:94-111,116-167`); `Fault` +
  `stopped()` (`:177-185`); `Interrupted` (`admission_ledger_test.cpp:247-254,311-322` [review #55]).
- Mutation → red: feeding the cancel callback into `wait_drained` as the `external_fault` argument
  (`admission_ledger.h:231-235`) → the pending-ticket cancel test (`generation_close_test.cpp:116-125`) goes red.
- Extends: `generation_close_test.cpp` (whole), `admission_ledger_test.cpp` :255-267, :369-407 [review #55].

### B. Routes — duplicate, missing, range and weight integrity

**B1 — Duplicate route for one slot; exactly-once publication.**
- Invariant: one route per (token, top-k slot): publish writes each owned route exactly once (one `atomicAdd` per
  matching id, `moe_mailbox_ops.hip:263-269` [review #18]); the route-mark CAS-traps a second route for a slot
  (`moe_mailbox_ops.hip:550` [review #23]); the owner map gives each expert exactly one helper (digest/`valid_self`,
  `moe_remote_shm_test.cpp:139-142,161-169`); the TP reference asserts "every helper-owned route is published exactly
  once" (`tp_exactly_once_test.cpp:269-272`).
- Drives: `route_role` (`moe_remote_shm.h:63-69` [review-reverified #47: publish iff in_range && helper_owned &&
  consumer]), `slot_of`/`consumer_of`; the TP2 reference (`tp_exactly_once_test.cpp:109-146`); route-mark CAS —
  compile-only.
- Inputs: the TP2 model (both helpers own routes of one token — `tp_exactly_once_test.cpp:455-467` [review #57]); a
  mutated owner map with the same expert bit set in two helpers (duplicate ownership).
- Expected: sum equals the one-device reference bit for bit (`tp_exactly_once_test.cpp:434` [review #57]); duplicate
  ownership is rejected at owner validation or, if admitted, breaks the exactly-once count.
- Mutation → red: `skip_mask_on_non_consumer` / `both_ranks_add_helper_rows` (`tp_exactly_once_test.cpp:448-451`
  [review #57]) must keep breaking the sum; a duplicate owner bit double-adds the helper row → red.
- Extends: `tp_exactly_once_test.cpp` (whole); new: duplicate-ownership map check extending
  `moe_remote_shm_test.cpp:122-186` (descriptor mutation/digest).

**B2 — Missing route / no-row tokens.**
- Invariant: a helper writes only the tokens it was routed to — [v2] the comment is at
  `moe_lane_reduce.h:43-44` ("Tokens without a route are not written; the engine's merge reads only tokens it routed
  here", review #2; v1 mis-cited :44-45), `any` gate `:64` [review #2]; the helper refuses an empty request
  (`lane_request_valid` requires `route_count > 0`, `moe_lane_common.h:66` [review #8]); the engine's merge reads only
  `remote_slot`/`local_index` sources (`moe_mailbox_ops.hip:587-593,636-639` [review #24 — `remote_slot[slot]` is
  derived from `rmask` at :590-591]); a locally missing row for a routed token is counted by shadow, not merged
  (`moe_mailbox_ops.hip:744-761` [review #29]).
- Drives: the `lane_reduce_tokens` arithmetic on CPU (`moe_lane_reduce.h:45-86`); shadow missing-row path —
  compile-only; `lane_request_valid` (`moe_lane_common.h:57-71` [review #8]).
- Inputs: a step where the helper's request for one token drops one of its routes (short `route_count`), while the
  engine's rmask still marks the token routed there.
- Expected: the helper row is the weighted sum of the routes actually computed, so the merged result moves outside
  the bf16 bound (`tp_exactly_once_test.cpp:402-417`); shadow counts the row bad (`moe_mailbox_ops.hip:755-761`);
  an empty request is refused by `lane_request_valid`.
- Mutation → red: the merge reading a helper row for a token whose rmask is 0 (`moe_mailbox_ops.hip:636-638`) →
  unwritten/stale data → red.
- Extends: `tp_exactly_once_test.cpp:509-516` (the all-no-route case) — add the per-token missing-route variant;
  `moe_remote_shm_test.cpp:235-239` (`request_slot_valid` battery) — add the `route_count` cell.

**B3 — Route range and weight integrity.**
- Invariant: every published Route has `0 <= token < rows`, `slot < top_k` (route-mark check
  `moe_mailbox_ops.hip:545` [review #23]); the wire carries the rank-local expert id `le = ids[i] - expert_base`
  (`moe_mailbox_ops.hip:255-256` [review #17] — the struct comment says "global expert id", `moe_remote_shm.h:85`
  [review #48: the comment and the publisher really do disagree]); `weight_bf16` equals the router weight plane
  (`moe_mailbox_ops.hip:267` [review #18], cross-checked at `:549` [review #23]); out-of-range ids are neither
  counted nor published (`moe_mailbox_ops.hip:256,260` [review #17]).
- Drives: `publish_launch` validation (`moe_mailbox_ops.hip:950-1031`: dtypes ids I32 / ew **BF16** / x BF16 / aq
  E4M3 / as F32 / aq_base E4M3 at `:981-983` [review #33, "All 19 anchors exact"]).
- Inputs: a route with `token == rows`; a `weight_bf16` differing from `ew` by one ulp; an expert id outside
  `[expert_base, expert_base + n_expert)`.
- Expected: out-of-range ignored at publish (no route written, no heat count); weight mismatch → device trap
  (`moe_mailbox_ops.hip:549`) — recorded as compile-only contract; the BF16 `ew` hard requirement enforced by launch
  validation (`:981`).
- Mutation → red: publish emitting the global id (dropping the `- expert_base`, `moe_mailbox_ops.hip:255`) → the
  helper's `slot_map[le]`/owner lookup indexes out of range → the host test asserting wire id == rank-local id goes
  red.
- Extends: new host route-field battery extending `moe_remote_shm_test.cpp:261-314`
  (`SharedMapping_ReleaseAcquire` writes one manual Route `{0,23,0x3f80,7}` at `:277` [review #59: "literally at 277"]).

### C. Chunks — empty and split

**C1 — Empty step publishes nothing.**
- Invariant: a step with no owned routes publishes no request: no sequence increment
  (`moe_mailbox_ops.hip:290` [review #19: `if (!step_nr[k]) continue;` before the `atomicAdd(sequence …)` at :291]),
  `published[slot]` stays 0 (`:378` only when `step_nr[k]`), no combine word (`:383` only when `gen`); an empty helper
  tail in a combined step leaves `cs.seq[k] == 0` and publishes no request or completion
  (`combine_epoch_test.cpp:71-74,183-186`).
- Drives: publisher-shaped combine (`combine_epoch_test.cpp:28-188`); publish kernel empty-path — compile-only.
- Inputs: a 3-helper step with helper 2's owner bits cleared (zero routes), rows spanning several chunks.
- Expected: combine succeeds over helpers 0-1; the route mask has no helper-2 bit (`combine_epoch_test.cpp:109-111`);
  the empty-tail words stay 0 (`:183-186`).
- Mutation → red: the publish kernel allocating a sequence for an empty helper (drop the `step_nr[k]` guard,
  `moe_mailbox_ops.hip:290`) → a ring entry exists with `route_count == 0` → the route-mark identity
  (`q->route_count == 0` → trap, `moe_mailbox_ops.hip:539` [review #23]) / `lane_request_valid`
  (`moe_lane_common.h:66`) goes red.
- Extends: `combine_epoch_test.cpp` `publisher_shaped_combine(..., empty_tail=true)` (`:342-349` [review #58]).

**C2 — Split chunks: one publish per chunk, ordered after the chunk's rows.**
- Invariant: combined rows are chunked at `kCombineChunkRows = 256` (`moe_remote_shm.h:36` [review #46]); every chunk
  publishes its done word exactly once — the block that completes the chunk (`prev + 1 == in_chunk`, guard
  `moe_lane_reduce.h:36` [review #1]) fences and system-releases `seq_out[chunk]` (`lane_chunk_publish`,
  `moe_lane_reduce.h:27-40`: count :35, fence :37, release :38 [review #1]); the engine waits per chunk: the chunk's
  first block polls the host word and mirrors it into device memory (`moe_mailbox_ops.hip:599-619` [review #26]);
  exactly one poller per chunk (`moe_remote_shm_test.cpp:200-219` [review #59]).
- Drives: `combine_step` (`worker_combine.h` [via wire doc §2 row 2; include per FX7]), `lane_chunk_publish`
  (`moe_lane_reduce.h:27-40`), `combine_chunk_wait` (test `moe_remote_shm_test.cpp:200-219`).
- Inputs: rows ∈ {255, 256, 257, 2·256+9, 2·256+64} (existing: `combine_epoch_test.cpp:30,277`).
- Expected: `ch.done[c] == generation` for every chunk (`combine_epoch_test.cpp:174-175,302-303`); the combined plane
  equals the route-masked fp16 sum row by row (`:179-182,305-307`).
- Mutation → red: a second block of the chunk also publishing its done word (drop the `prev + 1 == in_chunk` guard,
  `moe_lane_reduce.h:36`) → an early/torn chunk word; the CPU test asserts exactly one publisher per chunk via the
  counter and that the word lands after the fence → red.
- Extends: `combine_epoch_test.cpp:28-188,195-340` + `moe_remote_shm_test.cpp:200-219`.

**C3 — fp16 fallback: the combined row the combiner cannot hold.**
- Invariant: a combined row outside fp16 range carries `kCombineFallback = 0x7E01` in its first element
  (`moe_remote_shm.h:29` [review #46]); the engine's add reads such a row from the helpers' own bf16 planes instead
  (`moe_mailbox_ops.hip:595-596` comment, `:621-622` `use_combined = ... != kCombineFallback` [review #25]).
- Drives: the combine pool fp16 add (`combine_f16.h` — host AVX, `<immintrin.h>` [ownership doc §2];
  `combine_pool_test.cpp`, `combine_f16_test.cpp` — UNVERIFIED, not read this session); `mailbox_add_rows_kernel` —
  compile-only.
- Inputs: a token whose two helper rows sum above fp16 max (and one subnormal case).
- Expected: the combined plane row is marked `0x7E01`; the add's result equals the bf16-plane sum within the bf16
  bound (`tp_exactly_once_test.cpp:402-417`).
- Mutation → red: the add consuming the fallback marker as data (drop the `kCombineFallback` check,
  `moe_mailbox_ops.hip:622`) → red.
- Extends: `combine_pool_test.cpp` / `combine_f16_test.cpp` (pool arithmetic — UNVERIFIED bodies); the fallback cell
  is new, extending the tp bf16 bound (`tp_exactly_once_test.cpp:499-508`).

**C4 — Stale-epoch combine refused before any chunk.**
- Invariant: a combine whose staged step's epoch is no longer active is refused before any chunk is published, and
  the outstanding generation keeps the drain open (no completion invented) (`combine_epoch_test.cpp:326-338`
  [review #58: expecteds :334-336]).
- Drives: `combine_step` + `r3::epoch::Controller` (`combine_epoch_test.cpp:485-499` for the real controller).
- Expected: `!combine_step`, no `cs.done`, no `ch.done[0]`, `!combine_quiesced` (`combine_epoch_test.cpp:334-336`).
- Mutation → red: publishing a chunk before the epoch check → red (`:341-342` fixture invariant).
- Extends: `combine_epoch_test.cpp:326-338` (F3 re-runs with the real Controller in place of the manual `active_epoch`
  bump).

**C5 — Stalled combine escapes only on fault.** [v2: mutation named, per review §C]
- Invariant: a missing chunk stalls the combine; `helper_fault` releases it **without** publishing a done word
  (`combine_epoch_test.cpp:467-503` [review #58: comment+setup verified to :469]); the engine's waits trap on
  `helper_fault` instead of hanging (`moe_mailbox_ops.hip:426-427` combine wait [review #22], `:444` lane wait
  [review #21]) — compile-only.
- Drives: the stall/fault scenario of `combine_epoch_test.cpp:467-503` (whole); the two wait traps — compile-only.
- Inputs: a combined step with one chunk's rows never published; then `helper_fault = 1` mid-stall.
- Expected: before the fault the combine stalls (no `cs.done`); after it, `combine_step` returns failure and **no
  done word was published** for the stalled chunk; the engine-side wait would fast-fail (compile-only contract).
- Mutation → red: (host) the fault-escape path also publishes the stalled chunk's done word → the
  "no completion invented" check in `combine_epoch_test.cpp:467-503` goes red; (device, compile-only) drop the
  `helper_fault` check from the combine wait (`moe_mailbox_ops.hip:426-427`) → the stall becomes an unbounded
  spin instead of a fast fail → the G5 grep-contract goes red.
- Extends: `combine_epoch_test.cpp:467-503` (whole stall/fault scenario).

### D. `done_sequence` hand-off and the RAD20 park limit (the F2s join contract — now established facts)

**D1 — Exact-equality completion over the real mapping.**
- Invariant: completion is a single system-scope release of `done_sequence` — `lane_publish_done`
  (`moe_lane_reduce.h:158-169` [review #4: exact; gate :160 `sequence > publish_limit → return`, `trace[4]` :161,
  release `lane_store_sys_rel` :168]; `lane_store_sys_rel` = `__hip_atomic_store(__ATOMIC_RELEASE,
  __HIP_MEMORY_SCOPE_SYSTEM)`, `moe_lane_common.h:50-52` [review #7]) — and the engine's wait is the exact `!= seq`
  spin with a system-scope acquire, one request in flight per lane (`moe_mailbox_ops.hip:441-447` [review #21: exact
  match comment :441-443, helper-fault fail-fast :444, 4e9-spin bound :446]). No other per-request store crosses the
  link (`moe_lane_reduce.h:162-167` [review #6]).
- Drives: FX1 segment + a helper **thread** standing in for the helper lane (write the result plane via the
  `lane_reduce_tokens` arithmetic, `moe_lane_reduce.h:45-86`; drain; release via the production release primitive —
  on the CPU native backend whatever replaces `lane_store_sys_rel`, with release/system-scope semantics); the
  `mailbox_wait_helpers` wait as the engine side (`moe_mailbox_ops.hip:414-467`). [v2, per review §D note:] if the
  host backend exposes no system-scope atomic, the harness uses the mapped-link futex analogue already proven in
  `moe_remote_shm_test.cpp:261-314` (the visibility tail at :308-311, "helper result becomes visible through done
  release", read this session) — D1's red mutation (relaxed load) then targets the futex ordering instead; the
  primitive choice is recorded, not assumed.
- Inputs: lane L, request sequence `seq`; pre-seed `done_sequence = seq - 1` (must wait), then `seq` (must pass), then
  a pre-seeded future `seq + 1` with the real release still at `seq - 1` (must NOT pass early).
- Expected: the wait blocks until the exact word; a future word from a later burst release is never accepted early
  (the point of exact-match, `moe_mailbox_ops.hip:441-443` [review #21]); `helper_fault` set mid-wait exits without
  completion (`:444`).
- Mutation → red: `>=` instead of `!=` (future word passes early) → red; a relaxed load in place of the system
  acquire → the reader observes the result row before the helper wrote it (helper thread delays the plane write past
  the release) → red.
- Extends: `moe_remote_shm_test.cpp:261-314` (`SharedMapping_ReleaseAcquire`) — add the exact-match and future-word
  cells. [v2] The device-side release after the native in-place gather is an established F2s fact (§0.1; evidence
  location UNVERIFIED); F3 tests the host-side contract only.

**D2 — RAD20 park gate: a parked lane publishes nothing.**
- Invariant: a pre-queued wait released at burst end whose `sequence` exceeds the lane's `publish_limit` (device
  memory set by the helper CPU while it parks; default `UINT32_MAX`) publishes **nothing** — the RAD20 comment
  ("pre-queued wait released at burst end … publishes nothing") is at `moe_lane_reduce.h:149-151` [review #5], the
  gate at `:160` [review #4]; setting sites `moe_remote_gpu.h:1298-1300` [review-reverified #50:
  `set_publish_limit` at 1298-1302] and `worker_lanes.h:332` [review-reverified #51: the park path
  `if (!collect(lane, last) || !gpu_.set_publish_limit(lane, last)) …`, reset to `UINT32_MAX` at :334 after
  drain+sync].
- Drives: the `lane_publish_done` equivalent on CPU + the `publish_limit` word; the drain predicate requiring
  release + stream sync + consumed-parent proof before the closure ACK (`combine_epoch_test.cpp:429-465`
  [review #58]; [v2] `publish_done_identity` at `moe_remote_shm.h:1191-1203`, whose leading comment references
  `acknowledge_lane_drain`'s release, and `lane_quiesced` starting at `:1207` — review #49 corrects v1's
  name/range pairing).
- Inputs: `publish_limit = seq - 1`, completed request `seq`; then `publish_limit = seq`, next request.
- Expected: `done_sequence` unchanged under park (the `sequence > publish_limit → return` gate, review #4); the
  engine's pre-queued wait stays pending; raising the limit publishes; the drain ACK path of
  `combine_epoch_test.cpp:446-465` holds (queued pre-queued waits block the ACK).
- Mutation → red: dropping the limit gate (`moe_lane_reduce.h:160`) → a parked lane completes pre-queued waits early
  → the quiescence/ACK tests go red.
- Extends: `moe_remote_shm_test.cpp:221-256` (`Lane_DrainAndRequestIdentity` [review #59]) +
  `combine_epoch_test.cpp:429-465`; the park-limit cell is new.

**D3 — Ordering: gather → store drain → release; in-place gather (y == x).**
- Invariant: every mapped-host result writer drains its posted stores (`s_waitcnt_vscnt null,0` / `s_wait_storecnt`,
  `moe_lane_reduce.h:77-83` scalar and `:140-145` vector [review #3: exact, both kernels, gfx12/gfx10-11 split])
  before the later release flag; the in-place gather writes `h.x` (or `w.moe` under a separate FP32 combine) which
  publish consumed **before** the join may write it (wire doc Missed 4: gather read set `{edn, ew, sorted/inv, sout,
  sgate}`, sole write `h.x`, `rad_block_moe_q.h:1739-1740,2391-2395,343` [via wire doc §3]; fused path behind
  separate_fp32_combine refused, `bc_moe_remote_block.h:74-78` [via wire doc]). [v2] The in-place gather y==x and the
  `done_sequence` release after the native gather are **established F2s facts** (lead RESUME 2026-12-03; RUM19.md:70(2)
  — the spike's job was exactly to record these); the F2s evidence document's location is UNVERIFIED (§0.1).
- Drives: F3 asserts the same ordering on CPU: the release is issued only after a store-drain fence and the row is
  visible (helper thread + mapped segment).
- Expected: the D1-style reader never sees a released-but-undrained row.
- Mutation → red: releasing before the drain → a reader thread interleaves and observes the stale row → red.
- Extends: D1; F2s evidence (RUM19.md:70(2); evidence doc location UNVERIFIED).

### E. Worker exit and repeated restart

**E1 — Helper death with tickets in flight.**
- Invariant: a helper fault faults the ledger (`wait_drained` external fault → `Fault`, `admission_ledger.h:240-243`
  [review #41]; `admit` external fault → `Fault`, `:110-113`); a precommit abort waits for participant cleanup before
  any retry (`moe_remote_epoch_test.cpp:262-267,533`); the active epoch never advances on a faulted copy
  (`moe_remote_epoch_test.cpp:267-268`).
- Drives: `Controller::fail(FaultCode::HELPER_DEAD/UPLOAD)` (`worker_epoch.h`), `Ledger` (`admission_ledger.h`), the
  drain wait.
- Inputs: in-flight parent; helper 0 dies before commit; retry; second attempt; mid-copy upload fault.
- Expected: `Fault` + `stopped()`; `can_propose()` false until cleanup ACKs (`moe_remote_epoch_test.cpp:597-627`);
  old output stays live (faulted copy abort, `forced_move_test.cpp:298,533-638` [assertion-name grep, v1 session]).
- Mutation → red: a faulted copy advancing `active_epoch` → red (`:268`); a retry before cleanup → red (`:623-625`).
- Extends: `moe_remote_epoch_test.cpp` (:219-276, :519-638), `forced_move_test.cpp` (UNVERIFIED bodies beyond the
  assertion grep).

**E2 — Worker exit while the engine waits.** [v2: mutation named, per review §C]
- Invariant: the engine's waits fail fast on `helper_fault` rather than hanging — lane wait `:443-444`, combine wait
  `:426-427`, chunk wait `:609-610` (`moe_mailbox_ops.hip` [review #21/#22/#26]) — compile-only contract; the host
  close path cancels blocked borrowers without faulting the ledger (`generation_close_test.cpp:94-111`).
- Drives: the wait traps — compile-only; `close_generation`/`await_drain` host side (`generation_close_test.cpp`).
- Inputs: engine-side wait pending on lane L; helper process exits (no release will come); then the host close with
  a blocked borrower.
- Expected: device: the wait exits via `helper_fault` before the 4e9-spin bound (`moe_mailbox_ops.hip:444` vs `:446`);
  host: `Cancelled` + `clean_stop()` (`generation_close_test.cpp:94-111`).
- Mutation → red: (device, compile-only) drop the `helper_fault` check from the lane wait
  (`moe_mailbox_ops.hip:443-444`) → the wait runs to the 4e9-spin bound or hangs instead of fast-failing → the G5
  grep-contract goes red; (host) the close path faults the ledger on a clean cancel → `clean_stop()` false → the
  cancel fixture (`generation_close_test.cpp:94-111`) and the fault-vs-clean separation
  (`admission_ledger_test.cpp:392-407` [review #55]) go red.
- Extends: `generation_close_test.cpp`; device contract recorded for the compile-only target (G5).

**E3 — Repeated restart.**
- Invariant: after a worker exit a new worker re-creates the segment under the same name; a late-exiting old creator
  must not remove the new segment (name takeover, `segment_version_test.cpp:62-85` [review #60, incl. "the late
  creator did not remove the newer segment" at :76]); the engine re-attaches only to a v26 segment of the right size
  (version gate `:39-59` [review #60: attach validation :47-59]; unsized segment cannot be mapped before sizing,
  `:87-129`); a fresh bootstrap re-seals; the owner re-upload is gated on retirement
  (`owner_generation_test.cpp:159-208` — UNVERIFIED body, v1 §6); hook serials are never reused
  (`hook_identity_test.cpp:38-49,102-110` — UNVERIFIED body, v1 §6).
- Drives: `Segment` (`worker_segment.h:32,37` [review #53]), deferred publication on the wire — [v2]
  `DeferredPublication_ManifestIdentity` at `moe_remote_shm_test.cpp:316-342`, read this session:
  `wire::layout_for` :324, `wire::init` :328, `wire::valid` → `Refusal::Unpublished` :332, `wire::publish` :337,
  `wire::valid` → `None` / `WrongIdentity` :338-339 (review #61 range question resolved); `seal_bootstrap`
  (`worker_bootstrap.h`; `owner_generation_test.cpp:42-44`), `build_bitmap`/`may_upload` (`owner_generation.h`),
  `LiveHook` (`hook_identity.h`).
- Inputs: N ≥ 2 restart cycles (exit worker → destroy segment → re-create → re-init → re-bootstrap → re-seal →
  re-upload → re-attach), plus the late-creator and unsized-name variants.
- Expected: every cycle attaches, seals, and uploads the filtered sealed generation
  (`owner_generation_test.cpp:305-308`); old handles refused (`hook_retire_test.cpp:77`); a corrupt seal is rejected,
  never treated as ready (`owner_generation_test.cpp:320-322`); ledger clean-stop/cancel cycle holds
  (`admission_ledger_test.cpp:369-391` [review #55]).
- Mutation → red: the old creator unlinking the new segment (drop the name-identity check —
  `segment_version_test.cpp:62-78`) → red; owner upload before the seal (`owner_generation_test.cpp:34-35`) → red.
- Extends: `segment_version_test.cpp:28-131`, `owner_generation_test.cpp:64-325`, `hook_identity_test.cpp`,
  `hook_retire_test.cpp`, `replay_bootstrap_test.cpp` (UNVERIFIED body).

**E4 — Clean stop vs fault stop.** [v2: mutation named, per review §C]
- Invariant: `close_generation` joins the worker **before** cancelling borrowers, frees nothing until all borrowers
  have left, leaves the ledger healthy (`clean_stop()`), and refuses later borrows (`generation_close_test.cpp:94-112`);
  a fault stop interrupts every waiter and is never clean ("a fault stop interrupts every waiter and is never clean",
  `admission_ledger_test.cpp:392-407` [review #55: exact check string at :401-402]); intake closes before the drain
  finishes (`hook_retire_test.cpp:89-95` — UNVERIFIED body).
- Drives: `close_generation`/`await_drain` (`generation_close_test.cpp` whole), `Ledger::wait_drained`
  (`admission_ledger.h:231`), `rank.retire` intake close (`hook_retire_test.cpp`).
- Inputs: a blocked borrower with a clean cancel; a blocked borrower with a fault; a blocked borrower with an
  interrupt; the retire sequence (retire → intake closed → drain → close).
- Expected: clean: `Cancelled`, `!stopped()`, `clean_stop()`, later borrows refused; fault: `Fault`, `stopped()`,
  never clean, every waiter interrupted; interrupt: `Interrupted`.
- Mutation → red: [v2] swap the `interrupted_`/`fault_` callback arguments into `wait_drained`
  (`admission_ledger.h:231-235`, as the existing test already does at `admission_ledger_test.cpp:392-407`) → a clean
  stop reports as fault (or a fault stop as clean) → red; `close_generation` frees the worker before the borrower
  leaves → use-after-free / the "refuses later borrows" check (`generation_close_test.cpp:94-112`) goes red.
- Extends: `generation_close_test.cpp`, `admission_ledger_test.cpp:369-407`, `hook_retire_test.cpp:66-97`.

### F. Exact merge (retained gate + real-segment cell + F1 part C moved cells)

**F1 — TP exactly-once, bit for bit.**
- Invariant: masking on every rank (`role.mask_local`) vs publishing on the consumer rank only (`role.publish`;
  `route_role`, `moe_remote_shm.h:63-69` [review-reverified #47]) makes helper rows enter the all-reduce exactly
  once; the TP sum equals the one-device reference bit for bit.
- Drives: `tp_exactly_once_test.cpp` (integer model :109-278; bf16 model :293-417 — body ranges UNVERIFIED per
  review §E, anchors :434/:448-451/:454-467/:469 review-confirmed #57).
- Expected: `:434` (integer bit-exact [review #57]), `:469` (fused exact); mutants red (`:448-451` [review #57]).
- Extends: `tp_exactly_once_test.cpp` — F3 re-runs as a gate.
- **F1s (new):** the same reference with the real v26 segment planes (real `layout_for`/`init`, real
  `result_offset`/`route_offset`), so the merge reads actual wire planes, not vectors. Mutation → red: the merge
  reads a result plane one slot off (the old `result_index(slot, rank)` form — cf. the live-contract mutation
  `moe_v26_gpu_contract_test.cpp:193-195`) → red.
- [v2] **F1c (new, scope moved from F1 part C, RUM19.md:70(1); rad0091 README Outcome "not covered"):**
  - *local-versus-helper result slots:* a token whose result plane row is supplied by a **local** row on one rank and a
    **helper** row on the other must merge exactly once. Extends the existing both-helpers model
    (`tp_exactly_once_test.cpp:455-467` [review #57]) by replacing one helper with a local contributor. Mutation →
    red: the local row is added even though the helper owns the route (double count) → the bit-exact sum (:434)
    breaks.
  - *mixed expert classes:* a step mixing the bare BF16 arm (rad0091's class) with a second expert class in one
    routed step. The rad0091 arm is single-class only (README: "Mixed expert classes … not covered"); F3's merge
    tests must show the class mix does not corrupt the exactly-once accounting. Mutation → red: the class boundary
    is dropped from the route accounting (routes of the second class counted into the first class's heat/owner bits)
    → the per-class result plane goes wrong. The second class's host row availability (quantised routed arm) is the
    named F1 gap (F0/F1 evidence README: `host_experts_test.cpp:197-198`, no `gated_had_quant_i8g` in libavx) — if no
    host row exists for the second class, the cell is recorded as an explicit refusal, not a silent fallback
    (RUM19.md:60).

**F2 — add/inject within the bf16 bound; no-route exactness.** [v2: mutation named, per review §C]
- Invariant: the add + reducing write and the inject + fused gather each stay within the derived bf16 bound of the
  all-local fused path (`tp_exactly_once_test.cpp:280-417`); a step with no helper route gives inject == local bit for
  bit (`:509-516`); every injected row takes a spare sorted row with weight exactly bf16 1 (`:454` [review #57],
  `:207-209`; inject kernel `moe_mailbox_ops.hip:685-723`, `kInjectWeightBf16` :708 [review #28],
  `eoff` live-count init :667-676 [review #27]); inject is refused in shadow mode and mask-only mode
  (`moe_mailbox_ops.hip:1156,1158-1164` [review #33]).
- Drives: the tp bound machinery; inject/add kernels — compile-only for the device contracts.
- Inputs: seed set (existing); skewed helpers (`tp_exactly_once_test.cpp:517-542` — UNVERIFIED body, anchor :509-516
  from v1 read); the no-route step; a one-ulp-over-bound add case.
- Expected: all within bound; no-route inject == local bit for bit (`:509-516`); refuse cells return the right error
  (G4 battery).
- Mutation → red: [v2] (i) widen the derived bf16 bound by one ulp (`tp_exactly_once_test.cpp:402-417` bound
  computation) → the one-ulp-over case passes → red; (ii) allow inject on a no-route step (drop the gate) →
  `inject == local` exactness (`:509-516`) breaks → red; (iii) inject weight set to bf16 1+1ulp instead of exactly 1
  (`moe_mailbox_ops.hip:708`) → the no-route cell drifts → red.
- Extends: `tp_exactly_once_test.cpp:499-542`.
- **F2s (new):** the inject cell on the real segment (F1s fixture): `inject_slot` spare-row invariant
  (`tp_exactly_once_test.cpp:200-209`), `eoff` live-count init (`moe_mailbox_ops.hip:667-676` [review #27]),
  non-consumer live-slot trap (`moe_mailbox_ops.hip:698` [review #28]) — compile-only contract. Mutation → red: the
  trap anchor deleted → G5 grep-contract red.

### G. Native-context integration (the F3 delta — no existing test covers these)

**G1 — Real native stream + events on the hook.**
- Invariant: the hook's completion/event machinery works with native `RadStream`/`RadEvent`, not stubs. [v2, per
  review #44:] the `Ev` policy interface spec is the comment at `admission_completion.h:31-33` (`using Event; static
  int create(Event*) (>= 0 ok); static void destroy(Event); static int record(Event, void* stream) (>= 0 ok);
  static int query(Event) (1 complete, 0 pending, < 0 error)` — read this session); the policy statement is the file
  header `admission_completion.h:3-6`; the three real binding sites: `RadEvents`
  (`moe_remote_hook.cpp:107-114`, `struct RadEvents` 107-113 + `using RankCompletion = RankCompletion<RadEvents>`
  :114 [review-reverified #52]), `StubEvents` (`admission_ledger_test.cpp:26-38` [review #55]), `FakeEvent`
  (`mailbox_completion_test.cpp:81-97` [review #56]). v1's misattributed quote is removed. The owner-generation
  uploader (stream + 2 events + pinned staging + async H2D + host query; `moe_remote_hook.cpp:52-53,587,593,
  574/776/1421,606-619,1244` [via ownership doc §2/§3]) needs the HOST_WAIT event (`rad_event_create`,
  `dispatch.cpp:933` [via ownership doc §1]).
- Drives: FX3 + FX4 + FX2; the `V23EngineOwners_RetirementUnlocksUpload` scenario
  (`owner_generation_test.cpp:180-208` — UNVERIFIED body, v1 §6) with the `FakeOwnerStream` (:138-158) replaced by
  the real native-stream upload.
- Inputs: serve slot 0, admit a ticket pinning it; upload the inactive slot; event completes; retire; re-upload the
  recycled slot.
- Expected: upload event incomplete until the stream drains (`rad_event_query` 0 → 1, `admission_completion.h:95-97`
  [review #43]); `may_upload` gates on retirement (`can_replace_generation` `admission_ledger.h:271` [review #45 left
  UNSUPPORTED there — re-anchored this session by grep at :271] + `owner_generation_test.cpp:171-177`); `ready()`
  requires exact generation + completed event (`owner_generation_test.cpp:194-207`).
- Mutation → red: an upload reported ready without its event completing (the stub shortcut) → red
  (`:204-205`); `rad_event_query < 0` → `Fault` (as `admission_ledger_test.cpp:190-193` asserts for the stub [review
  #55]).
- Extends: `owner_generation_test.cpp:138-209` — the fake version stays as the red-mutation gate; G1 is the green
  side on real objects.

**G2 — Host-mapped segment through the native allocation.**
- Invariant: the segment is device-visible to both sides via `RAD_MEM_HOST_MAPPED` + `rad_dev_host_ptr`
  (`rad_device.h:19,55-59` [via ownership doc §1/§3]), replacing `hipHostRegister` (helper
  `worker_segment.h:92-96` [review #53]; engine `moe_remote_hook.cpp:1199` [via wire doc Missed 1]); the exchanged
  words (`request_sequence`, `done_sequence`, result rows) are visible across the native mapping with the D1
  release/acquire.
- Drives: the D1 scenario through the native host-mapped allocation instead of the test's own `mmap` + stubbed
  register (`segment_version_test.cpp:14-23` stubs `hipHostRegister` with a counter [review #60] — F3 must not stub).
- Inputs: a v26 segment; attach validation; the D1 release/acquire over the native mapping; a short mapping and a
  wrong-mapping control.
- Expected: attach validation passes (as `segment_version_test.cpp:47-59` asserts for the stubbed register [review
  #60]); D1 visibility holds; no `hipHostRegister` anywhere in the F3 process; a bad mapping is refused
  (`wire::valid` → `BadMapping`, `moe_remote_shm_test.cpp:182-183`).
- Mutation → red: mapping a short/foreign segment → refused; a relaxed release → the D1 red.
- Extends: `segment_version_test.cpp:28-59` with the HIP stub removed.

**G3 — Ticket setter and sealer on the native stream, real events.**
- Invariant: `set_ticket` writes the cell **and** arms the parent's device counting slot
  (`step_ticket_kernel.h:14-19` [review #11]) and is stream-ordered before the publish — [v2] the verbatim
  "deliberately not r4dchain*: AQL emits its barrier bit" is `moe_mailbox_ops.hip:1318` only [review #12];
  `step_ticket_kernel.h:5-13` paraphrases ("Neither chaining nor overlap attributes are attached …"). The sealer
  posts the host-mapped stamp with `ticket_id` **last** and system release (`store_seal_stamp`,
  `moe_mailbox_ops.hip:871-877` [review #31]), only when `seal_ready` (`consumption_ring.h:40-46` [review #13]),
  copying only changed lane/combine records (`moe_mailbox_ops.hip:908-922` [review #32]); an invalid stamp still
  reaches the terminal event so the host can name the failure and poison the ledger
  (`moe_mailbox_ops.hip:902-907`, sentinels :886,:892-894 [review #32]).
- Drives: `r3_moe_ticket_launch`/`r3_moe_seal_launch` (`moe_mailbox_ops.hip:1314-1333` [review #36]) on the native
  host stream; FX3.
- Inputs: parent t: `try_admit` + `bind` (`admission_ledger.h:100-122`) + `rank.arm` (`admission_completion.h:66-72`
  [review #43]); `ticket_launch(t)`; one pass (publish counts, finish consumes — host counters through the
  `consumption` predicates); `seal_launch(t)`; `rank.record(t)` (`admission_completion.h:74-81` [review #43]);
  `host_complete`; `poll` (`admission_ledger.h:176`).
- Expected: t retires only after the event completes **and** the sealed stamp matches
  (`admission_completion.h:90-114` [review #43]); an early seal (counts mismatch) is refused — no lane/combine ACK
  (`moe_mailbox_ops.hip:904-907` [review #32]); the invalid-receipt sentinel poisons without retiring
  (`mailbox_completion_test.cpp:157-181` — body UNVERIFIED per review §E).
- Mutation → red: sealing before the last finish (consumed < published) → no ACK, ledger never retires, drain hangs →
  red (the pattern `mailbox_completion_test.cpp:141-146`); storing `ticket_id` before the counts
  (`moe_mailbox_ops.hip:871-876` order [review #31]) → `prove` reads a torn stamp → red (the `__ATOMIC_ACQUIRE` loads
  `admission_completion.h:100-102` [review #43]).
- Extends: `mailbox_completion_test.cpp:132-156` + `admission_ledger_test.cpp:82-197` (StubEvents) — G3 binds real
  `RadEvent`.

**G4 — Launch through the row interface on the native stream: schema and refusal battery.**
- Invariant: the ticket setter, sealer and the five mailbox ops are registered rows
  (`kPublish/kAdd/kShadow/kMaskRef/kInject`, `moe_mailbox_ops.hip:1237-1310` [review #35]; `r3_moe_mailbox_row` table
  0…4 = Publish/Add/Shadow/MaskRef/Inject `:1339-1346` [review #35]) whose launch bodies today cast the native
  `RadStream` to `hipStream_t` and call `hipLaunchKernelGGL` — 19 sites [review-reverified #37-38: "exactly 19
  `hipLaunchKernelGGL` calls" in the host launch region 925-1346, "Confirmed in all 19 sites read"]. F3 must either
  keep that cast proven on the native host stream or re-express them through the native row interface (ownership doc
  "What F3 must provide"). **The design's principal open risk** (review §D.2). Either way the row `init`/`launch`
  entry points are the test surface, and every shape/dtype refusal returns the right error with a once-only reason
  (`moe_mailbox_ops.hip:961-967` reject lambda [review #33]).
- Drives: `mailbox_init` (`moe_mailbox_ops.hip:931-948`), `publish_launch` (`:950-1031`), `mask_ref_launch`
  (`:1033-1059`), `add_launch` (`:1078-1132`), `inject_launch` (`:1137-1193`), `shadow_launch` (`:1195-1235`); the
  schema table (`:97-113`, `r3_moe_mailbox_schema_count/_at` `:1335-1338` [review #35]).
- Inputs (refusal cells, all [review #33, "All 19 anchors exact"]): layer outside the protocol bound (`:968`); fused
  ∉ {0,1} (`:969`); rows 0 or > max_rows (`:970`); hidden/top_k mismatch (`:971-972`); expert range (`:973`); null
  operand (`:974`); rank < 2 (`:975`); operand row-count mismatch (`:976-977`); ids/ew width ≠ top_k (`:978`);
  activation/scale width (`:979-980`); dtype violations — the BF16-ew hard requirement (`:981-983`); non-contiguous
  operand (`:984-985`); staged rows not a whole-row offset inside the full activation buffer (`:987-991`); heat
  histogram LDS overflow (`:1013-1014`, "refuse, never truncate"); add in mask-only without `mask_ref`
  (`:1036,1104`); inject under shadow (`:1156`); inject under mask-only (`:1158-1164`); mask_ref with restore ∉ {0,1}
  or slots ∉ 0 mod top_k (`:1041-1047`); shadow without shadow buffers (`:1198`).
- Expected: each → `RAD_E_SHAPE`/`RAD_E_STATE` (never a device launch); valid calls → `RAD_OK` and
  `hipGetLastError == hipSuccess` on the native stream (`:1030` et al. [review #34]).
- Mutation → red: relaxing any bound (e.g. `rows <= max_rows` → `rows < max_rows`, `:970`) → a previously valid launch
  is refused, or a previously refused one launches → red; a row table missing a row (cf.
  `moe_mailbox_lifetime_test.cpp:19-30`) → red.
- Extends: `moe_mailbox_lifetime_test.cpp` (row enumeration) + `moe_v26_gpu_contract_test.cpp:142-199` (live-contract
  mutation guards) — G4 adds the launch-validation battery on the native stream, host-only.

**G5 — Compile-only matched HIP contract (device fail-closed, no card).**
- Invariant: the device-side fail-closed behaviour stays in the matched HIP targets and compiles: publish traps
  (`moe_mailbox_ops.hip:194-199` [review #15], `:209-210` [review #15], `:224` [review #15]); wait traps
  (`:426-427` [review #22], `:443-447` [review #21]); route-mark traps (`:523,533-540,545,549,550` [review #23]);
  inject traps (`:698,705` [review #28]); finish traps (`:832-833,841` [review #30]); seal sentinels
  (`:886,892-894,904-907` [review #32]); the helper-side publish-limit gate (`moe_lane_reduce.h:158-160`
  [review #4]). Report compiler/ABI, exported symbols, row/schema and unsupported bands (RUM19.md:44).
- Inputs: every matched target (engine component, helper, the three HIP test files `moe_mailbox_ops.hip`,
  `ticket_replay_test.hip`, `route_compact_test.hip`) under the pinned HIP/ABI.
- Expected: clean compile; `r3_moe_mailbox_*` exports unchanged (row table `moe_mailbox_ops.hip:1335-1346` [review
  #35]); the contract anchors still present in source (grep contract, as `moe_v26_gpu_contract_test.cpp:142-199`
  does for the live v26 paths).
- Mutation → red: deleting any trap (e.g. the 4e9-spin bound, `:446` [review #21]) → the extended grep-contract test
  fails → red without a card.
- Extends: `moe_v26_gpu_contract_test.cpp:142-199` (live-contract guards) — extend the anchor list with the trap
  sites above.

**G6 — No fake positive (meta-rule, checkable).**
- Invariant: every new F3 test touches real native objects — host-backend stream, `rad_event_*`, native allocation,
  real shm segment — never `StubEvents`/`FakeEvent`/stubbed `hipHostRegister`; and **every** test names its red
  mutation — [v2] now true for all entries including C5, E2, E4, F2 (review §C). RUM19.md:44: "no fake positive
  result".
- Drives: a harness flag that swaps in a no-op stream/event.
- Expected: with the swap, every G test (and A1/A2/A3/G3 in their event-bearing form) goes red or hangs — **not**
  green.
- Mutation → red: (this is the mutation) the swap itself.

## 3. What F3 must not claim

- CPU stream tests do not prove AQL IPC or performance (RUM19.md:44). `ticket_replay_test.hip` is a GPU proxy — its
  header says it "proves the queue/lane protocol on HIP streams, NOT AQL's PlayRun barrier and foreign-packet
  detection" (`ticket_replay_test.hip:1-12` — header UNVERIFIED per review §E; body not opened). F3 compiles it; it
  does not run it.
- No runtime-device entry until F5 review (RUM19.md:44; RUM19.md:68: "No GPU before common F5 gate").
- `done_sequence` cannot be replaced by a native event (ownership doc "What F3 must provide"; wire doc Missed 3) —
  the release/acquire over the mapped link and the one-request-in-flight-per-lane invariant
  (`moe_mailbox_ops.hip:441-443` [review #21]) must survive bit-for-bit.
- No native API launches an arbitrary function or waits on a value: `hipStreamWaitValue32`
  (`moe_remote_gpu.h:719-722` [via ownership doc §3 4.1.2]) and the occupancy queries (`:61-74` [via ownership doc §3
  4.1.3]) have no native counterpart — G4's decision records what happens to them.
- [v2] F2s-recorded device facts (native stream/event behaviour, y==x in-place gather, `done_sequence` release, park
  limit) are **spike evidence, not F3 tests** (RUM19.md:70(3): "F2s is a risk spike and qualifies nothing"); F3 tests
  the host-side contracts they anchor. The F2s evidence document location is UNVERIFIED (§0.1).
- [v2] rad0091 is `state="untested"`, `kind="diagnostic"` (patch.toml, read this session) and "Experimental and
  GPU-unqualified … in no production set" (README) — F3 may use its run recipe and oracle pattern but must not cite
  it as a qualified baseline.

## 4. Answers to the F2→F3 interface questions

The F2 report's "F2 final status" (`codex-f2w/f2-fixes-report.md:77-83`) lists nine F3 interface questions (:83).
Each answer below: F2's current state (verified this session in `codex-f2w/src/core/engine_bringup.cpp` and the
report) → concrete proposal anchored in the retained moe-remote headers → the §2 test that pins it. These are
**proposals for the F3 implementation** — the mechanism each cites already exists and is test-covered.

**Q1 — Reservation/release ownership.**
- F2 state: `execute_container_batch` takes `before_writes`/`after_writes` callbacks (:4571-4573, invoked at
  :4584-4586) and a `cancelled` predicate (`materialize_selected_container` :4606, checked :4610); no reservation
  object of its own exists.
- Proposal: reservation/release stays owned by the **engine admission ledger** — the hook's scheduler admits each
  helper-visible commit as a parent ticket (`try_admit` `admission_ledger.h:100-103`) and binds it to a generation
  slot (`bind` :122); release is the ordered retirement after per-rank seal proof (`poll` :176 with
  `RankCompletion::prove` `admission_completion.h:90-114`). The F2 loader never touches the ledger: its
  `before_writes`/`cancelled` hooks are preflight/cancel points only (Q5).
- Pinned by: A2 (stale ticket vs admission), G3 (ticket/seal on the native stream), A3 (cancel reclaims the id).

**Q2 — Exclusive destination ownership throughout commit.**
- F2 state: `materialize_selected_container` targets "private, bounded bytes; caller buffers and Program pointer
  tables remain unmodified until all native reads, workers and cancellation checks succeed" (:4599-4601), with a
  destination-interval overlap check (:4639-4641); `execute_container_batch`'s contract: "Existing engine tiers still
  own readiness; selected host batches publish only after this returns success and the caller has committed all
  destinations" (:4563-4566); no cancellation between copies because "a returned error after an earlier copy would
  introduce partial-output-on-error" (report :9, :83).
- Proposal: map F2's destination exclusivity onto moe-remote's **two-slot generation ownership**: a commit may target
  only the generation slot that is not currently live; liveness proof is `consumption::arm`/`owns`
  (`consumption_ring.h:25-34` [review #13]) plus `can_replace_generation` (`admission_ledger.h:271`). The host-side
  interval check (:4639-4641) is the load-time analog of the device-side duplicate-route CAS
  (`moe_mailbox_ops.hip:550` [review #23]); "unchanged on error" (report :83) matches the ledger's
  cancel-is-not-a-fault invariant (`admission_ledger.h:140-158` [review #40]) — a failed commit leaves the
  destination untouched and the ledger healthy (`clean_stop()`). For remote-placeholder weights, the startup path
  publishes and **skips local loading entirely** (`bc_moe_remote_publish_placeholder`,
  `engine_bringup.cpp:4841` — read this session): the helper owns that destination, and the engine's exclusivity
  obligation is to never write it.
- Pinned by: G1 (retirement gates re-upload), F1s/F2s (real planes, one-slot-off red), E4 (clean vs fault stop).

**Q3 — Owner-controlled synchronized readiness publication afterward.**
- F2 state: publish-after-commit is the rule (:4563-4566); the mapped tier is "published, not loaded" through the
  residency table and `WeightInfo::ptr` (:4853-4867, `mover.publish_mapped` :4883 — read this session).
- Proposal: three existing owner-controlled readiness channels, no new one:
  1. per-request: the lane's `done_sequence` exact-equality release — the **only** per-request store that crosses
     the link (`moe_lane_reduce.h:158-169` [review #4-#6]), published by the helper after its own stream's gather +
     store-drain (`:77-83` [review #3]);
  2. per-generation: the owner upload completes when `may_upload` (retirement-gated, `admission_ledger.h:271`)
     allows and the terminal event is recorded/proven (`admission_completion.h:74-81,90-114` [review #43]) —
     F2's commit→publish ordering is the host instance of this;
  3. drain: `publish_done_identity` (`moe_remote_shm.h:1191-1203`) / `lane_quiesced` (`:1207+`) close the
     generation (`combine_epoch_test.cpp:429-465` [review #58]).
- Pinned by: D1 (exact equality over the real mapping), D2 (park gate), G3 (seal ordering), D3 (gather→drain→
  release, y==x).

**Q4 — Ticket/epoch/stale-result rejection.**
- F2 state: a stale result = an old buffer generation or a pre-restart segment being consumed as current; F2 has
  its own interval/encoding checks but no identity protocol.
- Proposal: reuse the identity triple `{ticket_id, placement_epoch, generation_slot}` end to end: the immutable pass
  copy (`mailbox_completion.h:28-41` [review #10]) + `matches_request` against the engine-owned Request words
  (`:45-52` [review #10]); the ledger live window `(last_id_ - count_, last_id_]` (`admission_ledger.h:327-335`
  [review #39]) + `valid()` (:129-135 [review #39]); `prove` faults on epoch/slot mismatch, naming the parent
  (`admission_completion.h:103-111` [review #43]); `seal_ready` requires `owns()`
  (`consumption_ring.h:32-46` [review #13]); and at the segment level, `wire::segment_identity` +
  `Refusal::WrongIdentity` for a foreign segment even with same shape/topology
  (`moe_remote_shm_test.cpp:317-321,338-339` — read this session). A stale F2 refill (old clip, old generation)
  fails the `placement_epoch` match at `prove` — it is a named Fault, never a silent accept.
- Pinned by: A1 (pass copy vs cell), A2 (stale vs admission), E3 (restart identity), G3 (seal match).

**Q5 — Cancellation before commit versus future rollback semantics.**
- F2 state: the single precommit cancel point is retained; **no** cancellation check is added between copies
  (report :9, :83 — an error return there would break the unchanged-on-error contract).
- Proposal: keep exactly that shape, mapped onto the ledger: pre-bind cancellation = `Ledger::cancel`
  (`admission_ledger.h:140-158` [review #40]) — returns only an unused unbound tail reservation and reclaims the
  provisional id so the ring cannot alias; post-bind failure = **no rollback** — a `Fault` stop
  (`wait_drained` external fault `:240-243` [review #41]) with abort-cleanup-before-retry
  (`moe_remote_epoch_test.cpp:262-267,597-627`). The ledger's id reclamation *is* F3's rollback unit: a reservation
  can be discarded before bind; a bound parent is never rolled back, only faulted or retired in order.
- Pinned by: A3 (id reclamation), A4 (cancel vs interrupt vs fault at the gates), E1 (death with tickets in flight).

**Q6 — Replacement ownership for live startup/refill buffers.**
- F2 state: startup (:5011/:5035) and refill (:5151/:5203) plan through the same `plan_container_weight`
  (:4508) and execute through the same `execute_container_batch` (:4567) — verified this session; refill writes
  resident destinations (report item 4, :11).
- Proposal: the live startup buffer = the generation the engine has **armed** (`consumption::arm`,
  `consumption_ring.h:25-29` [review #13]); replacement (refill) may target only the **other** slot
  (`generation_slot < 2`, `seal_ready` `consumption_ring.h:42`) and is gated on the previous occupant's retirement
  (`can_replace_generation` `admission_ledger.h:271`; the upload-before-retirement refusal pattern
  `owner_generation_test.cpp:159-179` — UNVERIFIED body, v1 §6). F2's explicit refill clip + checked preflight
  (report :7-8) write the non-live slot **before** any publication (Q3) — the armed/live slot is never written by a
  refiller.
- Pinned by: G1 (RetirementUnlocksUpload with the real native stream), A2 (ordered retirement), E3 (re-upload after
  restart).

**Q7 — Native stream/event completion.**
- F2 state: completion today is synchronous (pool.finish at :4593); the F2 report names "native stream/event
  completion" as an open F3 question (:83).
- Proposal: the loader's "commit complete" becomes a **terminal event on the owner stream**, exactly as the
  retained join already does per parent: `Ev::record` once per parent and rank (`admission_completion.h:74-81`
  [review #43]), `Ev::query` 1/0/<0 semantics (:31-33 spec [review #44's correction — the spec is at 31-33]),
  `prove` requiring event-complete **and** seal-match (:90-114 [review #43]); production binding `RadEvents`
  (`moe_remote_hook.cpp:107-114` [review-reverified #52]); the upload path needs the HOST_WAIT event
  (`dispatch.cpp:933` [via ownership doc §1]). No synchronous-completion shortcut may satisfy a ticket: that is the
  fake-positive class G6 rules out.
- Pinned by: G1, G3, A2 (re-run with RadEvents in place of StubEvents).

**Q8 — Frozen Program/provider receipt lifetimes.**
- F2 state: the hand-built plan fixture "lacked a slab class" and had to be repaired with a complete static plan
  (report :11); rad0091 binds synthetic operands to real Program handles (README); "caller buffers and Program
  pointer tables remain unmodified until … success" (:4599-4601).
- Proposal: a receipt (frozen plan / program handle) is valid only while its **hook generation is live**: `LiveHook`
  serials are never reused across reopens (`hook_identity_test.cpp:38-49` same-address reopen, `:102-110`
  exhaustion — UNVERIFIED bodies, v1 §6), `serial_for_owner` (:126-143) binds a serial to one owner, retire cancels
  pending seal waits (`hook_retire_test.cpp:31-97`), and close waits for every borrower before freeing
  (`generation_close_test.cpp:47-112`). A new hook (post-restart) issues fresh serials; an old receipt is refused,
  not silently re-validated — the same fail-closed shape as Q4's WrongIdentity.
- Pinned by: E3 (repeated restart, hook serials), E4 (close waits for borrowers).

**Q9 — Helper migration and deletion after parity.**
- F2 state: "existing helper loader migration is not proved by this slice" (codex.log audit, :1818 — F2 work-tree
  log, not the final report); the report's "Not proved" list (f2-fixes-report.md:81) does not claim parity.
- Proposal: migration is a **placement-epoch move** of the helper (`worker_epoch.h` `Controller`;
  `combine_epoch_test.cpp:477-499`), in which the active epoch never advances on a faulted copy
  (`moe_remote_epoch_test.cpp:267-268`) — so a migration failure is a Fault with old output live
  (`forced_move_test.cpp:298,533-638`). Deletion **after** parity is gated on three retained proofs: the F0
  deletion-impact register (`deletion-impact.md`, TASKS.md done line — nine headers read in full;
  `gemv_geometry.h` keep/relocate, `lane_publish_done` release must be reproduced), the exact-merge parity gate
  (`tp_exactly_once_test.cpp:434`), and the F5 review (RUM19.md:68: "No GPU before common F5 gate"; H5 legacy
  deletion is a later leased stage, TASKS.md:377). F3's job is to keep those gates green with the native context,
  not to delete.
- Pinned by: E1, F1 (parity gate), G5 (compile-only contract survives the cutover).

## 5. Reuse list (retained gates, run unchanged in F3)

Per RUM19.md:44, run as-is: `mailbox_completion_test.cpp`, `owner_generation_test.cpp`, `generation_close_test.cpp`,
`combine_epoch_test.cpp` (+ `combine_pool_test.cpp`, `combine_f16_test.cpp`), `hook_identity_test.cpp` +
`hook_retire_test.cpp`, `admission_ledger_test.cpp`, `moe_remote_shm_test.cpp` (+ `moe_remote_topology_v26_test.cpp`),
`segment_version_test.cpp`. Additional retained suites in the component that the new tests build on:
`tp_exactly_once_test.cpp`, `moe_v26_gpu_contract_test.cpp`, `forced_move_test.cpp`, `moe_remote_epoch_test.cpp`,
`replay_bootstrap_test.cpp`, `moe_mailbox_lifetime_test.cpp`. [v2] Plus the shipped F1 gate: **rad0091**
(`f1_native_routed_test`, main checkout patch dir; rerun inside the F2 work tree at 240 checks / 4 cases,
`f2-fixes-report.md:63`) — the host-backend native-context pattern F3's fixtures follow. Compile-only matched HIP
targets: `moe_mailbox_ops.hip`, `ticket_replay_test.hip`, `route_compact_test.hip`. Reviewer-verified anchors:
everything the review marked C in its §A (47 claims) is safe to reuse without re-verification; the review's §E
test bodies remain UNVERIFIED as listed.

## 6. UNVERIFIED / read-only-via-notes register

- **Read directly this session (v2):** `review-f3-test-design.md` (whole); `f2-fixes-report.md` (whole);
  `codex-f2w/src/core/engine_bringup.cpp` :4550-4660, :4780-4909 + caller grep (:4508, :4694, :4710, :5011, :5035,
  :5151, :5203); `moe_remote_shm_test.cpp` :308-347; rad0091 `patch.toml`, `README.md`, `SUMMARY.md` + payload grep
  (:3, :50, :55, :108, :240-270, :317-341, :609); RUM19.md :45-94; `admission_ledger.h` method-line grep (:122, :140,
  :176, :222, :231, :271). v1-session direct reads still stand (v1 §6 first paragraph).
- **[review-reverified]** (first review §A, all held): `moe_remote_shm.h:63-69,85`; `moe_remote_gpu.h:607,
  1298-1302`; `worker_lanes.h:332,334`; `moe_remote_hook.cpp:107-114`; `worker_segment.h:32,37,92-96`.
- **[via wire/ownership doc]** (verification notes; review §A re-checked 7 of them, all held): `moe_remote_shm.h:29,36,57,
  488-518,1191-1203` (names corrected per review #49: `publish_done_identity` 1191-1203, `lane_quiesced` from 1207);
  `bc_moe_remote_block.h:74-78,86-87,95-112,231`; `rad_block_moe_q.h:1739-1740,2232,2380-2395,323-327,343`;
  `moe_remote_hook.cpp:52-53,574,587,593,606-619,776,1199,1244,1250,1259`; `moe_remote_gpu.h:61-74,715-722,
  1350-1363`; `worker_container.h:12`; `worker_epoch.h:974-976,1124-1125`; `rad_device.h:17,19,55-59,62-77`;
  `rad_types.h:341`; `dispatch.cpp:933-934`.
- **UNVERIFIED (not read by me, the review, or the verified notes):** the **F2s evidence document location** (the
  facts are established per the lead's 2026-12-03 RESUME; no F2s record found under `docs/evidence/` this session);
  `combine_f16.h`, `combine_pool_test.cpp`, `combine_f16_test.cpp` bodies; `replay_bootstrap_test.cpp`,
  `moe_remote_topology_v26_test.cpp`, `helper_registration_test.cpp`, `helper_settings_test.cpp`,
  `helper_plugin_config_test.cpp` bodies; `moe_remote_epoch_test.cpp` / `forced_move_test.cpp` full bodies
  (assertion-name greps); `owner_generation_test.cpp`, `generation_close_test.cpp`, `hook_identity_test.cpp`,
  `hook_retire_test.cpp` bodies (review §E lists the same); `worker_epoch.h`, `worker_bootstrap.h`,
  `worker_container.h`, `worker_segment.h`, `moe_remote_hook.h/.cpp`, `moe_remote_gpu.h`, `r3_moe_worker.cpp` in
  full; `bc_moe_remote.h` hook ABI; rad0091 `f1_native_routed_test.cpp.src` full body (grep only); `f3-test-catalogue.md`
  beyond its header (IN PROGRESS, not relied on).
