# ENG11 managed native prequeue phase-error repair — 2026-12-09

## Root cause

The original prequeue-ON 459-token failure was a helper queue rejection, not a failed rad0102 device-table claim. The predecessor helper log contained `r3_moe_worker: lane 0 enqueue seq 8 failed rc=-22`, then the helper stopped.

`worker_lanes.h:329–339` parks a small lane by canceling and draining speculative prequeued waits, then rewinding the next request number to the last published request plus one. The managed `Claim::enqueue` (`native_prequeue_contract.h:22–27`) rejected all sequences at or below `last_queued_`, which still included waits discarded by parking. When the next burst reused one of those numbers, `enqueue_prequeue` (`moe_remote_gpu.h:146–147`) returned `-EINVAL`, and the lane loop (`worker_lanes.h:253–264`) stopped the helper. `moe_remote_hook.cpp:268–279` refuses a failed helper at the before-pass gate; the engine wraps that refusal in `RAD_E_STATE` at `rad0002_moe_remote_handoff/patch.py:1259`. The original short request passed, but the subsequent 459-token request failed after the idle/park transition.

The historical private caller did not have this additional sequence-claim gate. The fix changes only `Claim::resume`: once the claim is armed, canceled, and stream-drained, reset `last_queued_` to the saved publication limit before reopening. The rad0102 one-time claim, quiescence, table ownership, no-rebind and no-concurrent-lane restrictions remain unchanged.

## Verification

The new card-free regression reproduces speculative queued sequences 1–7, a publication fence at sequence 3, rejection until drain, replay from sequence 4 after reopen, and a second park/reopen cycle. Against the original contract it aborted (exit -6); against the repaired contract it passed. Additional checks:

- C++17 `-Werror -DNDEBUG` native prequeue contract passed.
- Managed CMake `r3_native_prequeue_contract_test` target built and CTest passed (1/1).
- `test_eng11_native_prequeue.py` passed (3/3).
- Incremental managed helper rebuild with `R3MOE_NATIVE_PREQUEUE=ON` passed. Corrected helper SHA256: `6f7a16dcafbba12ebdb32e7628bbdd8c0023087e9f8b5558ecc04c74597c411e`.

With a fresh GPU lease, the corrected prequeue-ON service answered the exact 459-token prompt with 16 generated tokens and clean shutdown, rather than failing at step 10. The owner-map SHA256 matched `edd9b2afbddae1ab503b7d3fbf1d25945234d4acd662a99d10685c36d41346e0`. A separately leased lifecycle test canceled a 459-token streaming response after the first streamed content chunk, served a subsequent request, stopped, reopened, served another request and stopped cleanly.

## Matched depth-3 measurement

Both separately leased arms used the historical 459-token prompt and 512-token output: **193 pure decode steps, zero mixed, 579 proposed, 317 accepted, 510 engine-counted pure-decode tokens**.

| Arm | Pure decode tok/s | Decode ms/step | Historical 512-ID/top-20 parity |
| --- | ---: | ---: | --- |
| Corrected prequeue ON | 177.630 | 14.8763 | Pass |
| Matched prequeue OFF | 162.886 | 16.2230 | Pass |
| Historical reference | 200.229 | 13.1974 | Reference |

ON and OFF quality responses were identical across all 512 chosen token IDs, all top-20 token IDs and all numeric logprobs (maximum ON/OFF delta zero). Both matched the historical 512 chosen IDs and top-20 sets; maximum numeric top-20 logprob delta versus history was `6.67572021484375e-06`. Both timed streams had output SHA256 `5d87c7d85916aac35ebb9a7e2a3de2705eef6039761ba7140b7ef6acdb12c360`.

One paired measurement puts prequeue ON about **9.05% ahead of OFF**, but **below the historical 200.229 tok/s**. Repeatability and historical throughput reproduction remain open; this is still an experimental, default-OFF build option. Each GPU session used an exclusive lease and released it on stop.
