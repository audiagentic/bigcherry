# Native helper adapter pass — 2026-12-05

**NOT READY.** A3 is unimplemented. This pass leaves production code unchanged
(+0/-0), with no native/legacy selector. RUM16/RUM19 remain pending. A scratch
context-binding prototype is retained with the coordination report; it is not a
request-bound helper adapter and is not proposed for shipment.

## What was exercised

The existing rad0091 BF16 and rad0094 IQ8R fixtures construct native
Builder/Program/MoeQ declarations and synthetic native weight views. Four host
executables were compiled against the preserved historical F1 rad_core and
libref/libavx DSOs. The controls retain their fixture callback; the prototypes
replace it with a Ctx subclass whose callback reads its own MoeQ pointer.
Recording stays disabled. The declaration, loader and request boundary were
not replaced. Every captured output is compared as BF16 bytes across the two
executables; host-probe.json records hashes and input artifacts.

| Native fixture | Assertions per executable | Output bytes per executable | Original/prototype |
| --- | ---: | ---: | --- |
| BF16 / libref | 202 | 370176 | identical |
| IQ8R / libavx | 1150 | 185600 | identical |

These are native-fixture preservation receipts, **not legacy Runner parity**.
They do not qualify a release, GPU execution, a helper request, selected real
checkpoint weights, IPC, completion visibility, engine start or performance.

## Why the requested deletion is not justified

Runner::set_weight_format in moe_remote_gpu.h accepts only MOE_FMT_W4NL64 and
MOE_FMT_FP8_E4M3_BLOCK. moe_backend.h declares those two formats. There is no
BF16 Runner baseline. Runner::enqueue_lane directly launches HIP kernels; the
CPU worker's compute_host is independent scalar code, not a host Runner.
Calling either a native fixture or compute_host a Runner comparison would
misstate the proof.

For quantised W4, RUM19 already distinguishes legacy E4M3 activations from the
native INT8 chain and explicitly forbids demanding bitwise cross-quantiser
equivalence. The host context-binding result does not resolve that numerical
contract. No kernel, activation type or enabled serving mode was changed.

## Exact execution consumers still to migrate

Paths below are relative to engines/radiance/components/moe-remote/ at
f3a16ba51. All remain unchanged.

| Site | Responsibility |
| --- | --- |
| r3_moe_worker.cpp:237,245 | Runner ownership/construction |
| worker_lanes.h:57,346 | lane service's Runner dependency |
| worker_lanes.h:220 | large-lane enqueue |
| worker_lanes.h:255 | small-lane prequeue enqueue |
| worker_harness.h:344 | replay/compare enqueue |
| worker_lanes.h:161,176,235,334 | sync, drain, collect and park |
| worker_harness.h:353,354 | compare completion/sync |
| r3_moe_worker.cpp:557 | separate CPU compute_host invocation |

Runner's load/allocate/prime_weight_layout, ownership and movement consumers
also retain its private layouts. Replacing only an enqueue call does not make
that loader or its format duplication dead. Native Program-selected storage,
request input/result binding and native event completion must migrate together
before deleting that glue.

## Equality before deletion, without a production dual path

Keep the unchanged legacy control in a separate frozen worktree/bundle. For a
format it actually supports, retain its real synthetic input/weight/route/output
bytes and kernel/activation identity before deleting anything. Exercise the
request-bound native adapter separately against an independent native host
oracle and that control. Apply the existing RUM19 cross-representation quality
gates where the activation representations differ; a specially chosen exact
case alone cannot establish general parity. BF16 needs a native reference
control because Runner has no such format. No new Runner format, selector or
compatibility shim is warranted.

Only after the host/request proof and lead review should the same change
replace both production lane calls and the harness consumer, preserve transport
prequeue/park/drain, remove the dead private compute/layout code, and show a
negative production-code delta. The lead's actual flashnext start/canary remains
required. This pass does not meet the brief's READY (partial) bar either: the
prototype supplies neither native declaration ownership nor request binding.

## Validation scope

Masked core/lab: **1220 passed, 19 skipped, 435 subtests passed**. Scoped
moe-remote native-graph host tests: **55/55 passed**; factory-bind (depends on
worker/mailbox) and the two GPU-labelled tests were excluded. The full component
release gate was not run.

The existing native build hook configured and rad_core compiled successfully
with the cached experimental source materialization identified in host-probe.json
and this worktree's component sources. HIP compile targets were explicitly
gfx1030; devices were masked and no device execution occurred. This includes
native core HIP object compilation, not worker/mailbox compilation. This cached
composition was not verified against the lead's chosen release. The historical
F1 fixture core/DSOs and this recent graph build are separate receipts.

No production source, active patch, archived patch, format admission or runtime
setting changed. Code +0/-0 fails the requested contraction goal. Only evidence
and authoritative planning/ledger records are committed locally; nothing pushed.
