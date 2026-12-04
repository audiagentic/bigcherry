# Native W4 request gate: NOT READY

The requested decode timing gate failed. No production enqueue was replaced.
The candidate executor and reproduction inputs are preserved in task scratch;
no unused executor, selector, compatibility path or loader is retained in product code.
This is a synthetic single-card result, not a Flash-Next engine-start proof.

## Observed result

One active expert, hidden 128, intermediate 256, top-k 1, rotated E4M3
activations, W4NL64 weights. Both paths used the same already-loaded device
weight pointers, identical activation bytes/scales and BF16 route weights.
All 66,688 output cells matched exactly; no cross-quantization tolerance was needed.

| Rows | Cells | Unequal bits | Native staged execution, us | Runner request, us |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0 | 160.422 | 79.412 |
| 8 | 1,024 | 0 | 237.721 | 83.435 |
| 512 | 65,536 | 0 | 298.385 | 399.435 |

Times are medians of 32 alternating pairs measured with a host monotonic clock,
including each path's completion wait. Native timing excludes request copies,
route extraction and result delivery; Runner includes its complete enqueue/sync.
This favors native execution, yet decode is 2.02x and 2.85x slower. The prefill
number does not establish a complete-request speedup. These short synthetic
trials are a rejection gate, not a production performance qualification.

## Implementation and execution difference

The candidate constructs its own Builder/Program/MoeQ/Ctx. It declares routes,
weights, rotated activation codes/scales, result and intermediate buffers.
MoeQ's existing `hr_in` extension avoids a second input quantizer. Its binding
callback consumes existing helper device weight views; there is no second loader.
Its enqueue copies request operands, runs the native step callback and copies
results on the native stream, without casting a HIP stream to RadStream.

Device declaration resolves `moe_scatter_i32`, two `moe_gemm_w4a8` operations,
`gated_had_quant_fp8` and `moe_gather_bf16`. Both native weight view layout tags
match the helper's `r4d.moew4nh64.w` / `r4d.moew4nh64.s` layouts and byte extents.
There is no observed declaration, scale-layout or numerical failure.

The execution difference is the kernel path: Runner's small lane selects packed
FP16 `lane_moe_gemv_w4h2` for both projections and the fused small-lane prologue.
Native uses the grouped W4NL64 row and separate scatter/gather. Its generic
selector uses `2*T <= 3*n_expert`; this two-expert declaration selects native
decode at one row and native prefill at eight rows. The one-row shortcut in the
native source is limited to `W4 == 1`, excluding W4NL64's `W4 == 2`.
A stage-by-stage attribution of the measured difference was not performed.

The synthetic container has four experts, of which Runner loads two; the native
program declares those two loaded experts. Every published route selects expert
zero. This deliberately tests one active expert, not the production expert-count
or model geometry. It does not establish production route admission or completeness.

## Validation and retained work

- Fresh native engine graph: worker and mailbox compile/link passed for gfx1030.
- Scoped moe-remote host tests: 56/56 passed, including factory binding.
- Final masked core/lab result is recorded in `receipt.json`.
- GPU3 lease only; other cards untouched; lease released after the gate failed.
- Both production enqueue sites, Runner construction, layout/load/prime, harness,
  CPU compute, residency, ownership and park/drain remain live and unchanged.
  No deletion is justified by a failed timing gate.

The initial parity harness incorrectly reused a host mapping as a device pointer
when re-enqueuing Runner. Two diagnostic runs faulted. Correcting the harness to
use `hipHostGetDevicePointer` removed the fault; the normal native callback then
passed all three equality cells and produced the table above. Those diagnostics
are retained and are not evidence of a native kernel defect.

Raw sources, candidate header, executable, synthetic RAD inputs and logs remain
under the task's `work/native-helper-adapter-2` scratch. `receipt.json` pins their
hashes. The harness is a scratch copy of the actual worker/Runner with a friend
for borrowing loaded views and a compare hook; it does not reimplement Runner.
The cached source composition is identified in the receipt and is not asserted
to be the lead's current release. No real engine declare/start/canary was run.

No push, PR, merge or cleanup is part of this pass. RUM16/RUM19 remain pending.
