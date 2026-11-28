# RSC18: a running request's KV growth keeps a device error (rad0073)

Question: the running loop treated any refusal of a KV growth as a full pool
(`docs/evidence/2026-11-29-rsc18-scheduler-tests`). With only `RAD_E_FULL` treated that way, do device errors reach
the request, and is serving unchanged?

## Card-free

`rsc18-assert-test.diff` adds one upstream `sched_test` case: two running requests, the older one's growth fails with
`RAD_E_DEVICE`, `RAD_E_NOMEM` or `RAD_E_FULL`. Without the patch it fails 4 checks (the request ends with -19 instead
of the error, e.g. -15; 3 eviction rounds instead of 0; the healthy request preempted; no batch built). With rad0073
`sched_test` (289 cases, 621,135 checks), `mem_test` (204), `kv_window_test` (8) and `paging_fence_test` (3) pass. They
were built host-only on the patched source and run by hand: managed builds set `RAD_BUILD_TESTS=OFF`, so CI does not
run them. CI runs `tools/tests/patch/test_radiance_rad0073.py` (patch mechanics).

## Live pairs: flashnext-4gpu

The layout whose cache lends to the experts, so the only one where a loan recall can return such an error.

- Base and candidate are managed lane builds of one tree, without and with experiment `growth-error-status` (engine
  sha256 `4034f0e1f5630612`, `c995ba018b898225`). Release 2030.8.2 configs, stock power, one managed start and one gpu
  lease an arm, 29 November 2026, 10:09 to 10:44 AEDT.
- Order A1 B1 B2 A2: 512-token prompts, 192 new tokens, temperature 0, seeds 7, 21, 42; then one 2K, 8K and 32K prompt.
  An arm value is the median over seeds; a cell is the mean of two arms.

| Streams | ms/step base, candidate | tok/step | TTFT ms (largest in batch) |
|---|---|---|---|
| 1 | 24.34, 24.34 | 3.35, 3.35 | 245, 242 |
| 6 | 47.39, 47.27 | 17.25, 17.02 | 1,200, 1,206 |
| 8 | 54.55, 53.64 | 22.20, 21.84 | 1,531, 1,537 |

| Prompt | TTFT ms base, candidate |
|---|---|
| 2K | 731, 731 |
| 8K | 3,084, 3,019 |
| 32K | 9,631, 9,480 |

- No difference outside the spread between arms of one build. Single runs scattered high in both builds (one stream
  33.6 ms in A1, six streams 76.1 ms in B1).
- The 32-token decodes after the 2K to 32K prompts read about 25 or about 35 ms a step. Base showed both values at 2K
  and 8K; at 32K both base arms read 25 and both candidate arms 35. To check that, one further start of each build
  (candidate, then base) ran five fresh 32K and five fresh 8K prompts with 128 new tokens: all twenty read 24.6 to
  24.8 ms a step, and the two builds matched run for run. The cause of the 35 ms mode was not looked for.
- No loan recall failed in any arm, so the new branch did not run live.

## Not covered

- Four other `ensure_from` callers (a held-back prefill chunk growing, a step issued ahead, the serial and block
  drafters) still skip their optional work on any negative status.
- The engine keeps serving after the failed request, as it did before. That carrying on after a loan recall fails with
  a device error is safe was not shown: an error in the step loop stops the engine, but a reclaim's error reaches only
  the scheduler.
