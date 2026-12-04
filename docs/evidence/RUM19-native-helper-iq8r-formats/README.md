# IQ8R helper format integration pass

Status: NOT READY. The requested production format dispatch is not implemented.
The W4NL64 and block-FP8 Runner paths are unchanged. This pass records a native
IQ8R geometry/oracle probe and the integration work that remains; it does not
qualify Qwen4 helper serving.

## Verified model geometry

The pinned Qwen4 config and candidate RAD metadata agree on hidden width 2048,
expert intermediate width 512, 256 routed experts and top-k 8. GU is 1024x2048;
down is 2048x512. The conversion inventory specifies signed INT8 codes, BF16
scales per 128 columns and fwht128. The helper container counts 41 layers,
including MTP; RAD metadata records 40 trunk layers.

No helper owner map exists in the inspected candidate deployment (it explicitly
has no helpers). The probe declares all 256 candidates. That is a full-candidate
boundary test, not a measured or invented experts-per-helper allocation.

## Integration findings

- `moe_backend.h` and `serving/experts.cpp` currently admit W4NL64 and block-FP8.
  A probe using the actual `bc::experts::Container`, `describe_expert` and
  `backend_accepts` rejects the Qwen4 candidate as format zero before loading.
  There are no helper-loaded IQ8R device views to borrow yet.
- The managed rad0002 `BcMoeRemote::declare_publish` explicitly materializes
  E4M3 input for local INT8 expert graphs. `moe_mailbox_ops.hip::publish_launch`
  requires E4M3 operands. Native `i8a8h` requires rotated signed INT8 activations.
  Those bytes cannot be reinterpreted or silently requantized.
- Runner prequeues small requests before their layer is known on the host. Its
  lane front end selects the current layer and generation's device pointer banks.
  The prior request candidate binds one fixed native weight set at Ctx init;
  simply attaching it to enqueue does not preserve dynamic layers, movement,
  prequeue cancellation or park/drain semantics.

A complete implementation must first extend the existing materialization owner
for the native IQ8R code/scale views, preserve typed native INT8 input in the
engine/mailbox boundary, and bind those views to native requests while preserving
lane completion and generation lifetime. Then add the single weight-format
execution dispatch and prove actual helper startup. This is unfinished work,
not a demonstrated impossibility of the requested design. No second loader,
selector flag, sidecar, IQ2 implementation or activation coercion was added.

## Evidence scope

The scratch oracle derives from the existing rad0094 F1C fixture. Only geometry,
row capacity and tested row counts change for the host run. It retains the
arithmetic-derived projection and gather bounds, zero-vector oracle control and
the one-percent scale-interval separation checks. This bound conditions GEMM
checks on the actual quantized activations; it does not independently qualify
silu/Hadamard quantization or model quality.

Final host checks: 6,725; gfx1030 and gfx1201: 6,726 each, zero failures.
Rows 1, 8 and 512 pass the existing scalar gate. Maximum error/bound ratios are
0.980382884 on host and 0.969579185 on both devices. Native inputs and weights
are synthetic; no checkpoint payload parity or Runner comparison is claimed.

The request candidate borrows the fixture's already-loaded native device weight
views, binds its existing stream, copies routes and native rotated INT8
activations in, and copies results out. Across 1,067,008 BF16 cells per backend,
its outputs are bit-equal to that backend's scalar-qualified native chain.
This proves the scratch request adapter, not the production helper loader,
mailbox, owner map, cancellation or completion protocol.

| Rows | gfx1030 request µs | gfx1201 request µs |
|---:|---:|---:|
| 1 | 216.005 | 195.950 |
| 8 | 426.511 | 240.429 |
| 512 | 5513.598 | 2647.383 |

Times are medians of 32 after one warmup. They include native request operand
and result copies and stream synchronization, exclude mailbox waits and helper
layer selection, and use the full-candidate synthetic declaration. The native
chain control also includes input Hadamard quantization; request inputs are
already quantized INT8. No serving throughput or quality claim is implied.
Both per-card leases were released.

The request-bound W4 candidate from pass 28 was adapted in scratch to declare
INT8 input and gated operands and to inspect the selected host/device domain.
The 149-line scratch candidate preserves 136 lines of the prior 147-line
candidate; the changes select native INT8 wire buffers and the preflight domain.
It remains scratch only. No candidate lines or Runner-adjacent production code
were retained in this pass.

The cached historical libr2 lacks i8a8h; the cached libr4d resolves native IQ8R
GU/down and gated INT8 quantization. The fresh current libr2 build and leased gfx1030 execution pass; details and
provider hashes are recorded in receipt.json. Cached source/provider identity is
explicit, and is not asserted to be the lead's current release composition.

Fresh masked native graph: worker and mailbox build passed; scoped moe-remote
host tests 56/56 passed including factory binding. Masked core and lab suites:
1,220 passed, 19 skipped, 435 subtests passed (182.41 seconds). These checks
validate the unchanged component, not a completed format dispatch.

No production engine declare/start/canary was run. No push, PR or merge is
requested by this pass. Raw reproducibility inputs and logs are preserved under
`work/native-helper-formats` in the configured work root, pinned by receipt.json.
