# F3 native expected-route completeness

Status: design only; production has **no expected-route completeness check**.
The host library, model and tests named below are parked in `tools/lab/radiance/route-completeness/`
(run with its `run.sh`); no component builds them. Plan item RUM31.
READ means source inspection, not execution. PROPOSED/UNVERIFIED means a new
native integration requirement. The host test below is a boundary characterization,
not native helper execution or a device visibility proof.

## READ: actual path and missing executor

The component `libr3/CMakeLists.txt` reads upstream libr4d sources, applies
`native/*.rw`, and builds device rows; libr2 does likewise with the shared
rewriter and its own unit list. `libr3/native/r4d_moe.hip.rw` changes the WMMA
inner loop, decode and block maps; `libr2/native/r4d_moe.hip.rw` omits integer
WMMA entrypoints. Neither is a host helper executor or completeness guard.
The word native in those kernel settings must not be mistaken for RUM19's
replacement of the helper's execution path.

In the composed Radiance sources, `arch/common/rad_block_moe_q.h` owns
`MoeQ::declare`, `step`, `step_rows` and `pass`. With `Config::ext_router`, the
caller supplies ids/weights; scatter, expert GU, activation, DN and gather still
use the native graph. `declare` checks the expert slice and external-router
wires, not whether every expected slot was delivered. `step_rows` slices each
pass by `c.rows`. `pass` calls `BcMoeRemote::after_route` before expert work and
`BcMoeRemote::merge` in place of gather. `bc_moe_remote_block.h` declares the
mailbox ops; after_route publishes and re-scatters after local masking, while
merge selects add or fused inject. Inject can overwrite routing weights.

The worker has not migrated: `r3_moe_worker.cpp` constructs
`r3_moe_gpu::Runner`; `worker_lanes.h::Lanes::run_large` calls
`enqueue_lane`/`sync_lane`, and small lanes prequeue GPU work. The CPU worker
calls `compute_host`, not `MoeQ::declare/step`. There is no native helper
request-to-Ctx binding, helper result wire, or completion-to-native-readiness
adapter to drive card-free. The F1 bare external-route native host graph is a
separate proof, not an implementation of that missing executor. The installed
Radiance CMake package exposes `radiance::abi`, not a core/Ctx testing target.
Do not replace the missing executor with a fake declare/step, the legacy CPU
reference, or copied scatter/gather arithmetic and call it native coverage.

READ transport facts, all in `engines/radiance/components/moe-remote/`:

- `moe_mailbox_ops.hip::mailbox_publish_kernel` builds Route records from ids,
  weights and ticket-selected ownership, then masks local ids. Helpers with no
  routes get no request/sequence. Published flags remain zero for them.
- `mailbox_route_mark_kernel` skips unpublished helpers; checks completion for
  noncombined requests, ticket/request identity, nonzero bounded route_count,
  route bounds and exact weight bits, then uses CAS to reject duplicate marks.
  Its loop visits only supplied routes; there is no independent expected set.
- `mailbox_completion.h::matches_request` is a shared production predicate for
  request sequence/epoch/generation identity. It does not check route_count,
  claim membership, or ticket equality against a Request ticket field: the wire
  `moe_remote_shm.h::Request` has no ticket ID.
- `worker_combine.h::combine_step` skips helpers with no published sequence,
  waits participating helpers' row subchunks using Request sequences, and
  publishes combined chunks. `ChunkDescriptor` is a sequence matrix/done table,
  not the model's independent route-count/claim records.

## PROPOSED/UNVERIFIED: exact integration points

1. **Declare/admission, before context reserve.** The future native helper
   executor must consume the shared native declaration and resolver, with
   external route inputs and a separately bound helper output. Admit only
   supported geometry, source encoding, row bands and ownership mapping. Declare
   immutable router snapshot storage, expected-set/claim storage and validation
   dependencies alongside the mailbox ops, including fused router/scatter and
   fused inject consumers. Do not add a second expert dispatch or allocator.
2. **Derive at engine handoff, before masking.** At the beginning of
   `BcMoeRemote::after_route`'s publish operation, before publish mutates ids,
   snapshot original router ids and exact BF16 weight bits plus ticket-selected
   ownership, layer, rank, expert-base/runtime map, pass row_base and extent.
   Derive each helper's `(token,slot)` set independently of Route records,
   route_count, sorted offsets and rmask. Include zero-weight routes. Normalize
   local pass tokens to parent tokens with row_base. Snapshot weights before
   any fused inject replaces them with ones. Fused routing must expose the
   same post-router/pre-mask boundary; disable admission for a path lacking it.
3. **Bind transport and native issue.** Freeze the expectation for the parent
   ticket/epoch/generation slot and each helper/pass sequence before request
   release. Bind that expectation to the native executor's external ids/weights
   and explicit output wire. Do not derive expected helper participation from
   published nonzero sequences: otherwise a completely omitted helper passes.
   Add an identity binding for ticket ID (wire extension or immutable sidecar);
   existing matches_request alone cannot prove it. Native scatter's deliberate
   dropping of negative/out-of-slice ids is not missing-route validation.
4. **Record claims, then gate every reader.** Retain claim attempts and failures
   at the route-mark seam rather than recording only successful CAS results.
   Compare exact membership/counts, helper and weight against the independent
   expectation. Native issue must reject an incomplete input before expert work;
   a second check after acquired completion must gate result consumption.
   For plain merge, order it before add; for fused merge, before inject; for
   streaming combine, validate each ready subchunk before its first reader and
   validate final union at tail completion. No invalid chunk may become visible
   merely because its sequence is done. Seal result-consumed only after all
   validated readers and final completion; retain expectation until retirement.

## PROPOSED model rules mapped to seams

`mailbox_route_expected.h` is a specification model, not an integration API.

| Model rule | Native/transport owner and gate |
| --- | --- |
| `derive`: valid dense router dimensions/ids, helper membership, exact weights including zero | Pre-mask handoff snapshot and admission; translate runtime expert map/base once |
| `derive`: contiguous ChunkPlan coverage, nonzero sequences, matching epoch/slot | Parent/pass planner before release; never infer coverage from arrived chunks |
| `same_identity`: ticket/epoch/generation and sequence match | Immutable request binding; mark and post-acquire readiness; full ticket binding is new |
| `evaluate`: missing/duplicate/unexpected, wrong helper/weight, independent count | Input validation and claim log; pre-reader validation of each chunk and final union |
| `evaluate`: pending or absent chunk, unfinished done | Wait state only while lifecycle says request is live; never authorize a reader |
| Empty planned chunks require ACK; empty whole set can complete | Explicit new protocol decision; current unpublished zero-route helpers are skipped |
| `evaluate`: cancelled, invalid, stale, replayed chunk | Lifecycle-latched refusal; request retirement and epoch isolation |
| `select`: one remote helper weighted row per token on layer % world, local/shadow rules | Native result merge/inject and TP integration; selection model proves no arithmetic |

Choose a concrete chunk protocol before implementing this design. One consistent
choice is the model's explicit plans and ACKs even for empty planned chunks.
That changes current zero-route publication. Another representation may omit
unpublished ranges but must independently prove their emptiness and coverage;
it cannot silently claim the current wire implements dense ChunkPlan semantics.
The model has no expert-ID claim field: production must additionally validate
that each slot's expert is the snapshot expert owned by that helper.

## PROPOSED refusal, retry and diagnostics

Refuse admission for bad geometry, masked/invalid snapshots, unsupported native
rows, missing identity/output/validation seams or invalid chunk plans. Refuse
and latch the parent failure for completed-but-incomplete route sets, duplicate
or unexpected claims, wrong helper/expert/weight, count disagreement, replay,
identity mismatch, cancellation, worker exit or restart invalidating ownership.
Never merge partial output, reuse stale rows, silently execute a local fallback,
or clear a latched failure on later evaluation of the same ticket.

Retry polling only for an unfinished, still-live matching request/chunk. Missing
claims while work is unfinished are pending; missing claims after done are a
protocol failure. A stale completion cannot satisfy the current wait and must be
reported; bounded wait/cancellation uses the authoritative lifecycle rather than
unbounded spin. Recovery requires retirement/drain and a newly admitted identity
and freshly derived expectations, not replay into the old request. Cancellation
must be latched outside the stateless model.

A failing check must report: stage and reason; parent ticket, layer, rank and
consumer; helper/lane; expected and observed sequence/epoch/generation; row_base,
pass/chunk range and index; expected, declared and claimed counts; missing,
duplicate, unexpected and wrong-helper/weight/expert keys (parent token,slot),
with bounded samples and total counts; done/status, pending/cancelled/fault state;
and whether any reader was authorized. Include exact expected/observed weight
bits for mismatch. Do not log model payloads or machine-local paths.

## Evidence limits and next test

The discrete `f3_native_route_seam_test` calls the real shared
`matches_request` predicate with full, shortened and empty declared route counts,
then shows that the proposed model rejects every single-slot omission from an
independently derived set. This proves an identity/completeness distinction,
not passage through the full route-mark kernel (which rejects zero count),
MoeQ, native helper completion, stale rows, hangs, IPC or device ordering.

Once the executor exists, the required test must instantiate its real native
Builder/Program/Ctx, bind CPU rows, snapshot full external routing, remove each
expected slot at the transport-to-native-input boundary, and run actual
`declare/step` under a bounded timeout. Record status and poison/reused output
rows for full, omitted, empty and split routes, including shrink/re-expand. Do
not infer numerical behavior from this boundary test. Device follow-up must
also resolve F2s: upstream `libr3d/r3d_moe_gather.hip` reads band M at line 118
and launches M at line 148 without bounding writes to the sliced output view;
`MoeQ::pass` supplies the smaller tail view. See experimental rad0093. Expected
route validation does not fix or prove safe that independent memory write bug.
