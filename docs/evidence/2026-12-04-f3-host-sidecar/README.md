# F3 expected-route host component

RUM19 host slice, based on fc5e7868a. Production does not call this header.
This is a BF16-bit contract implementation and host state-machine test,
not native helper execution or device visibility/TP numerical evidence.

`route_sidecar.h` owns derive, frozen Binding, stateless evaluate, bounded
ClaimLog and Parent latch in the existing moe-remote component. The generation
slot bound comes from `moe_shm::v26::kGenerationSlots`. Dense router snapshot
membership includes zero weights and uses parent tokens. Snapshot/ownership
sources may be mutated after construction without changing the frozen binding.

Freeze all pass bindings and helper sequences/ranges before any reader. Bindings
reject gaps, overlaps, duplicate chunk indices/sequences and invalid ranges.
A whole helper with a derived empty set stays silent; no empty ACK or Request
wire change is introduced. Chunk checks scope the expected set to the frozen
range. Final union requires every independently planned chunk, even when no
sequence was published. Report samples use an explicit caller diagnostic budget;
category totals remain exact. Reports contain typed metadata and exact bits,
not model payloads or machine-local paths.

ClaimLog is a serial host sweep owner, bounded by frozen range extent times
top-k, including failed CAS and other failed attempts. Unbound ranges cannot
allocate attempt storage. Overflow retains bounded attempts and total attempts,
refuses readers and latches when gated. Seal forbids replacing or appending a
new sweep. Parent freezes all passes, authorizes a scoped reader once, keeps
repeated sealed polls stable, and blocks delivery until every final union
passes. Any later failure poisons delivery even after an earlier scratch reader.
The first failure is retained across polls/passes. There is no latch reset API;
actual retirement/quiescence and re-admission remain with the existing lifecycle.
These types require one serial owner; they supply no cross-process access seam.

The scratch evaluate draft supplied fixture checks and empty T0–T17 bodies.
The component test replaces those placeholders with executed cases, adds split
streaming, bounded failed-attempt retention, overflow, all-pass latching and
poll idempotence. API names map spec Claim fields to `Claim::route` plus helper
and outcome, frozen chunk bindings to Plan/Binding, and report A–K to
Report/ChunkReport/Category. No floating comparison or expected-set fingerprint.

Validation (both ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES set to 99):

- Direct C++17 `-Wall -Wextra -Werror -UNDEBUG`: 1,983 evaluate/log/latch checks.
- ASan/UBSan: same host assertions, no reported memory/undefined-behavior errors.
- Existing component-tests runner: 56 of 56 pass. Both new targets rebuilt
  from the final source; derive reports 1,700 assertions.
  Existing runner: real build, registered-test discovery and
  CTest execution, scoped discovery to actual moe-remote descriptor. Both new
  targets are in CMake and component.toml; GPU-labelled tests stay excluded.
- Masked core/lab: 1,219 passed, 18 skipped, 435 subtests.
- Touched release/coupling/docs/patch catalog checks: 76 passed, 18 subtests.

The task scratch report contains exact command/build paths and progressive
receipts. A concurrent finish initially produced duplicate APIs and stale
453-check evidence. Both collision snapshots were preserved; that executable
was discarded as acceptance evidence. This receipt applies to the reconciled
source and fresh builds only.

Open acceptance: real native request/input/output binding; F32 external-router
versus BF16 transport and global/local expert naming; actual helper empty/split,
exit/restart, device release ordering and exact TP merge; immutable cross-process
CPU combine access (refused until a seam exists); the separate F2s gather-tail
write defect. RUM19 stays pending. RUM16 still requires independent GPT review
before a slice is called done, F5 review, H3/H4 leased parity/static cutover,
H5 legacy deletion after parity and H6 matched-upgrade/shared-kernel proof.
This host slice neither closes those gates nor changes production admission.

Focused mutations use isolated copied headers and the actual component tests;
each must compile and exit 1 at a named assertion (crash is not accepted).

| Disabled behavior | Required first failing assertion |
| --- | --- |
| Reader poll idempotence | same sealed chunk poll stable without second reader authorization |
| Unique frozen sequences | split repeated frozen sequence refused |
| Missing-route keys | T1 every single omission exact missing key |
| Final omitted helper check | T9 absent nonempty helper terminal missing entire set |
| Zero-weight retention | PROPOSED every owned cell kept, zero weights among them |
| Parent row_base normalization | PROPOSED parent token is local row plus row_base, rest unchanged |
| Expert comparison | T6 same owner wrong expert |
| Helper comparison | T5 wrong helper exact key |
| Weight comparison | T7 bitwise mismatch exact key |
| Ticket equality | T11 each frozen envelope field checked |
| Frozen sequence equality | T11 each frozen envelope field checked |
| Owning generation slot bound | PROPOSED generation slot out of range refused |
| Failed-attempt retention | every failure outcome retained at mark seam |
| Sticky log overflow | overflow exact attempt total retained |
| Parent fault input | T13 later complete cannot clear cancelled parent |
| Final-union delivery requirement | no partial delivery before any gate |
| Duplicate detection | T3 successful or failed duplicate retained |
| Three-way counts | T1 count invalid exact total |
