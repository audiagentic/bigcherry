# Review: f3-test-design-v2.md (RUM19 F3 host-only transport tests)

Reviewed 2026-12-03 by claude27b-big (plan librarian/reviewer), for bigcherry-1 (lead).
Reviewed doc: `<dev-root>/tmp/rum19-f0-f1/lib/f3-test-design-v2.md` ("F3v2",
claude27b-3). Source checked against the implementation worktree
`<dev-root>/worktrees/rum19-f3-host-tests/engines/radiance/
components/moe-remote/` (per the lead's instruction). Read-only; nothing run.

Method: opened 9 moe-remote files at the cited line ranges and compared each claim to the line.
I did **not** re-verify: (i) F2-tree `core/engine_bringup.cpp` anchors (§0.1, §4 Q1/Q2/Q6 — these
live in `codex-f2w/src`, author-verified, not the impl worktree); (ii) the `*_test.cpp` bodies the
doc itself marks UNVERIFIED (§6); (iii) upstream Radiance `rad_device.h`/`rad_types.h`/`dispatch.cpp`
([via ownership doc]). The `review #N` pointers refer to `lib/review-f3-test-design.md` (claude27b-rev,
v1) — I treat those as carried.

## (a) Every test names a mutation that turns it red — PASS

All 27 test entries in §2 (A1–A4, B1–B3, C1–C5, D1–D3, E1–E4, F1/F1s/F1c, F2/F2s, G1–G6) carry a
"Mutation → red" (or "Mutants red" / "Mutation → red (host)…(device, compile-only)") line naming a
concrete guard to drop or a value to corrupt. The four the v1 review flagged as having no named
mutation (C5, E2, E4, F2) now each name one (C5: fault-escape also publishes the stalled done word /
drop `helper_fault` from the combine wait; E2: drop `helper_fault` from the lane wait / close path
faults on clean cancel; E4: swap `interrupted_`/`fault_` args into `wait_drained`; F2: (i)/(ii)/(iii)
bound-widen / no-route-inject / 1+ulp weight). No test is a green-only assertion.

## (b) Truly host-only — PASS with one scoping correction (C2)

- Helper lanes are host **threads** on the mapped segment; the `done_sequence` release is a host
  atomic; G5 is toolchain-only (compiles the matched HIP targets, runs nothing). Correct (§0.2, §3).
- **D1/D3** depend on the host backend's release primitive having release/system-scope semantics
  (`lane_store_sys_rel` is `__hip_atomic_store(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)`,
  `moe_lane_common.h:50-52`). F3v2 handles this honestly: "if the host backend exposes no
  system-scope atomic, the harness uses the mapped-link futex analogue already proven in
  `moe_remote_shm_test.cpp:261-314` … the primitive choice is recorded, not assumed" (§2 D1). On the
  single-process host backend a plain release atomic satisfies system scope, so this stays host-only.
  No change needed; the treatment is correct.
- **G4 — the one host-only violation (see C2):** G4's *Expected* includes "valid calls → `RAD_OK` and
  `hipGetLastError == hipSuccess` on the native stream (`:1030`)". `publish_launch` and the mailbox
  kernels are in `moe_mailbox_ops.hip` (a `.hip` device file) — a *valid* call launches `__global__`
  kernels that do not exist in a `RAD_WITH_HIP=OFF` host build. Only the **refusal** cells (the
  `reject(...)` checks at `:968-1014`, which return before any launch) are genuinely host-runnable.
  F3v2 already names G4 "the design's principal open risk" (the `RadStream→hipStream_t` decision),
  but the *Expected* as written would have an implementer attempt a device launch in a host test.
  Split it (C2).

## (c) Nine F3 interface questions cite real headers, no invented API — PASS

Every Q in §4 cites named functions in retained moe-remote headers; I verified the key ones exist at
the cited lines and found no fabricated API:

| Q | APIs cited (verified this session) | Verdict |
|---|---|---|
| Q1 | `Ledger::try_admit` (admission_ledger.h:100-103), `bind` (:122), `poll` (:176); `RankCompletion::prove` (admission_completion.h:90-114) | real |
| Q2 | `consumption::arm/owns` (consumption_ring.h:25-34), `can_replace_generation` (admission_ledger.h:271), dup-route CAS (moe_mailbox_ops.hip:550); `bc_moe_remote_publish_placeholder` (engine_bringup.cpp:4841 — F2 tree, carried) | real |
| Q3 | `lane_publish_done` release (moe_lane_reduce.h:158-170 — see C1), drain (:77-84/:141-145); `record`/`prove` (admission_completion.h:74-81,90-114); `publish_done_identity` (moe_remote_shm.h:1191-1203), `lane_quiesced` (:1207) | real |
| Q4 | `pass_ticket`/`matches_request` (mailbox_completion.h:28-41,45-52); ledger live window (admission_ledger.h:327-335), `valid()` (:129-135); `prove` mismatch naming (admission_completion.h:103-111); `seal_ready` (consumption_ring.h:40-46) | real |
| Q5 | `cancel` (admission_ledger.h:140-158), external-fault `:240-243`; abort-cleanup (moe_remote_epoch_test.cpp — test, carried) | real |
| Q6 | `consumption::arm` (:25-29), `seal_ready` `generation_slot<2` (:42), `can_replace_generation` (admission_ledger.h:271) | real |
| Q7 | `Ev::record/query` (admission_completion.h:74-81,31-33 spec), `prove` (:90-114); `RadEvents` (moe_remote_hook.cpp:107-114); HOST_WAIT `rad_event_create` (dispatch.cpp:933 — upstream, [via ownership doc]) | real |
| Q8 | `LiveHook` serials, retire-intake, close-waits-borrowers (hook_identity_test/hook_retire_test/generation_close_test — the doc marks these UNVERIFIED, honestly) | real (bodies UNVERIFIED, as stated) |
| Q9 | `epoch::Controller` (worker_epoch.h), faulted-copy no-advance (moe_remote_epoch_test.cpp:267-268), parity gate (tp_exactly_once_test.cpp:434), F5 "no GPU before common F5 gate" (RUM19.md:68) | real |

The `Ev` policy interface (`create/destroy/record/query`) is exactly `admission_completion.h:31-33`
with the three real bindings `RadEvents`/`StubEvents`/`FakeEvent` — G1's re-anchoring (dropping v1's
misattributed quote) is correct.

## Cited-claim verification (moe-remote, rum19-f3-host-tests tree)

CONFIRMED unless noted. 28 distinct claims checked (well over the 15 floor):

| # | Claim (F3v2 §) | file:line | Verdict |
|---|---|---|---|
| 1 | pass-copy immutability rationale (A1) | moe_mailbox_ops.hip:154-156 | C (verbatim "immutable across plays") |
| 2 | `ticket = *ticket_cell` (A1) | moe_mailbox_ops.hip:193 | C |
| 3 | stamp slot `ticket_id % capacity` (A1) | moe_mailbox_ops.hip:195 | C |
| 4 | publish stores ticket into `published[]` (A1) | moe_mailbox_ops.hip:200-203 | C |
| 5 | exact-match wait `!= seq` + helper_fault trap + 4e9-spin (D1/E2/G5) | moe_mailbox_ops.hip:441-447 | C (comment "one request in flight a lane" :441-443; trap :444; bound :446) |
| 6 | `pass_ticket` trap on the copy (A1) | moe_mailbox_ops.hip:523 | C |
| 7 | `matches_request` + route_count bounds (A1) | moe_mailbox_ops.hip:538-540 | C |
| 8 | route range trap `token<0/≥rows, slot≥top_k` (B3) | moe_mailbox_ops.hip:545 | C |
| 9 | `weight_bf16 != ew[flat]` trap (B3) | moe_mailbox_ops.hip:549 | C |
| 10 | duplicate-route `atomicCAS` trap (B1) | moe_mailbox_ops.hip:550 | C |
| 11 | `le = ids[i] - expert_base`, rank-local id (B3) | moe_mailbox_ops.hip:255-256 | C |
| 12 | publish-once per owned route, `weight_bf16=ew[i]`, mask `ids[i]=-1` (B1/B3) | moe_mailbox_ops.hip:263-270 | C |
| 13 | empty step `if(!step_nr[k]) continue` before sequence add (C1) | moe_mailbox_ops.hip:290-291 | C |
| 14 | `published_count` add for the pass's requests (A1) | moe_mailbox_ops.hip:297-300 | C |
| 15 | ticket/seal launch + verbatim "deliberately not r4dchain*" (A1/G3) | moe_mailbox_ops.hip:1314-1333, :1318 | C (:1318 exact) |
| 16 | row table 0..4 = Publish/Add/Shadow/MaskRef/Inject (G4) | moe_mailbox_ops.hip:1335-1346 | C |
| 17 | `reject` lambda + 13 refusal anchors, dtype incl. BF16-ew (G4) | moe_mailbox_ops.hip:961-1014 | C (all 13 exact; "refuse, never truncate" :1014) |
| 18 | `kCombineFallback=0x7E01` (C3) | moe_remote_shm.h:29 | C |
| 19 | `kCombineChunkRows=256` (C2) | moe_remote_shm.h:36 | C |
| 20 | `combine_index = slots + consumer` (wire) | moe_remote_shm.h:57 | C |
| 21 | `route_role` publish=`in_range&&helper_owned&&consumer`, mask `&& !shadow` (B1/F1) | moe_remote_shm.h:63-70 | C (fn :68-69; cited :63-69 brackets struct+fn) |
| 22 | Route struct comment "global expert id" vs publisher's rank-local id (B3) | moe_remote_shm.h:85 + moe_mailbox_ops.hip:255 | C (the two really disagree) |
| 23 | `publish_done_identity` / `lane_quiesced` (Q3/D2) | moe_remote_shm.h:1191-1203 / :1207 | C (exact) |
| 24 | `published_ticket_offset` / `pass_ticket` / `matches_request` (A1/Q4) | mailbox_completion.h:22-24 / :28-41 / :45-52 | C |
| 25 | ledger `try_admit`/`bind`/`valid`/`cancel`(+`--last_id_`)/`poll`/`all_ranks_consumed`/`wait_drained`(interrupt/fault/cancel)/`can_replace_generation`/live-window (FX3/A2/A3/A4/Q5) | admission_ledger.h:100-103/122/129-135/140-158/176/222/231-259/271/327-335 | C (cancel fault block is :144-148; A3 cites :142-148 — :142-143 is its comment) |
| 26 | `Ev` spec / policy header / `arm` / `record` / `prove` / `query` / mismatch-naming (G1/Q7/A2) | admission_completion.h:31-33/3-6/66-72/74-81/90-114/95-97/103-111 | C |
| 27 | `arm`/`owns`/`seal_ready`(`published==consumed`) (A2/Q2/Q5/Q6) | consumption_ring.h:25-29/32-34/40-46 | C |
| 28 | `mailbox_set_ticket_kernel` cell-write/arm + paraphrase (A1/G3) | step_ticket_kernel.h:14-19, :17, :18, :5-13 | C |
| 29 | `Segment::open` `shm_open(O_CREAT\|O_EXCL)` + `ftruncate` (FX1/G2/E3) | worker_segment.h:32, :37 | C |
| 30 | helper `hipHostRegister(Portable\|Mapped)`+`hipHostGetDevicePointer` (FX1/G2) | worker_segment.h:92-96 | C |
| 31 | `RadEvents` binding + `RankCompletion<RadEvents>` (FX3/G1) | moe_remote_hook.cpp:107-114 | C (exact) |
| 32 | `lane_chunk_publish` count/guard/fence/release (C2) | moe_lane_reduce.h:28-41 | **WRONG (line drift)** — see C1: guard `:37`(doc :36), count `:36`(doc :35), fence `:38`(doc :37), release `:39`(doc :38) |
| 33 | "Tokens without a route are not written…" comment (B2) | moe_lane_reduce.h:43-45 | **WRONG (line drift)** — the sentence is `:45`; F3v2's [v2] ":43-44" (and v1's ":44-45") each miss it by one — see C1 |
| 34 | `any` gate (B2) | moe_lane_reduce.h:65 | **WRONG (line drift)** — F3v2 cites `:64` — see C1 |
| 35 | store-drain asm, scalar + vector, gfx12/gfx10-11 split (D3) | moe_lane_reduce.h:80-84 / :141-145 | C (F3v2 `:77-83`/`:140-145` brackets it; scalar drain is :81/:83) |
| 36 | RAD20 "pre-queued wait … publishes nothing" comment (D2) | moe_lane_reduce.h:150-152 | **WRONG (line drift)** — F3v2 cites `:149-151` — see C1 |
| 37 | `lane_publish_done` gate/trace/release (D1/D2/G5) | moe_lane_reduce.h:159-170 | **WRONG (line drift)** — gate `:161`(doc :160, via `lane_publish::permitted`), `trace[4]` `:162`(doc :161), `lane_store_sys_rel` `:169`(doc :168) — see C1 |

**Net:** 31 of 33 distinct claims CONFIRMED; the 3 "WRONG" verdicts are all the *same* phenomenon —
`moe_lane_reduce.h` anchors read one line low in the implementation worktree (C1). No claim is
UNSUPPORTED in the checked set; no invented API; no wrong *substance*.

## Corrections needed

**C1 (minor, systematic line drift — `moe_lane_reduce.h` only).** In the
`rum19-f3-host-tests` tree every `moe_lane_reduce.h` anchor in F3v2 is one line **low**; all other
files checked are exact. Corrected anchors for the implementer: `lane_chunk_publish` guard
`prev+1==in_chunk` **:37**, count **:36**, `__threadfence_system` **:38**, system-release
`seq_out[chunk]` **:39**; `any` gate **:65**; "Tokens without a route…" comment **:45** (block
:43-45); RAD20 comment **:150-152**; `lane_publish_done` signature **:159**, gate
`lane_publish::permitted(sequence, publish_limit)` **:161**, `q->trace[4]` **:162**, release
`lane_store_sys_rel(done_sequence, sequence)` **:169**. (Note the gate is via a `permitted()`
helper, not a literal `sequence > publish_limit` comparison — F3v2's paraphrase is fine, but the
line is :161.) Likely cause: the doc/v1-review was anchored to a `moe_lane_reduce.h` one line
shorter; re-confirm against the impl worktree before the job relies on them.

**C2 (substantive, host-only boundary — G4).** G4's *Expected* "valid calls → `RAD_OK` and
`hipGetLastError == hipSuccess` on the native stream" is not host-runnable (the valid path launches
`moe_mailbox_ops.hip` device kernels, absent under `RAD_WITH_HIP=OFF`). Scope G4's host test to the
**refusal battery** (the `reject(...)` cells at `:968-1014`, which return before any launch — these
are the genuinely host-only green/red), and move the valid-launch outcome to **G5 compile-only**
(or a device arm gated behind the F5 review), matching the doc's own "principal open risk" framing.
Without this, the implementer will hit a device launch inside a "host-only" test.

**C3 (factual, rad0091 location).** §0.1 says rad0091 is "in the main checkout". It is not: it was
authored in worktree `rum19-f1-patch` (branch `node/rum19-f1-patch`), uncommitted; the F2 report
states "The queued rad0091 package is absent from this task branch … Its queued Git objects are
available" (extracted from git object `5b2a481c1`). Correct the location so the implementer finds it
in the f1-patch worktree / as queued objects, not `main`.

**C4 (minor, precision — G4 "once-only").** The `reject` lambda prints at most **6** times
(`static std::atomic<int> said{0}; if (said.fetch_add(1) < 6)`, moe_mailbox_ops.hip:962-963); the
`:960` source comment says "Every refusal says why, once". F3v2 follows the comment ("once-only
reason"); the code is "≤6". Cosmetic.

**Not corrections (confirm-and-keep):** (i) the F2s evidence document being UNVERIFIED/absent is
correct — I also could not find it under `docs/evidence/`; the F2s *facts* stand on the lead's
RESUME, and F3v2 rightly treats them as spike evidence, not F3 tests (§3). (ii) D1/D3's
release-primitive dependency is handled correctly (futex-analogue fallback, "recorded, not
assumed"). (iii) §5's reuse list matches RUM19.md:44's eight named suites; the replay cases
(delayed/stale ticket A1/A2, cancellation A3/A4, duplicate/missing route B1/B2, empty/split chunks
C1/C2, worker exit E1/E2, repeated restart E3/E4) are all present. (iv) the [v2] fixes for the v1
review's C1 count / G1 misquote / line-drift items are applied.

## Verdict

usable with these corrections
