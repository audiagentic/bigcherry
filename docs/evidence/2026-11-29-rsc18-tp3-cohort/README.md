# RSC18: three-card TP3 scheduler and decode cohort for rad0073, and its cases in CI

## Cohort

Question: does rad0073 change serving on the three-card TP3 layout against the unchanged control?

Method: the two managed lane builds of the Flash-Next pairs (`../2026-11-29-rsc18-growth-error`), one tree without and
with rad0073 (engine sha256 `4034f0e1f5630612`, `c995ba018b898225`). Each arm ran its build's own engine through
`--engine-binary`, so no installed release's engine was used (a new release was installed on the host while the cohort
ran). Both read one native YAML: `qwen27b-tp3-long-q8` of release 2030.10.0 with the port, `stock` power and
`kv-cache-dtype: bf16_i8`. This is the config with the interleave and the prefill governor. One managed start and one
gpu lease an arm, order A B B A, 29 November 2026, 13:39 to 14:02 AEDT. The cells are those of
`../2026-11-29-vtp59-long-batch` (2 seeds each), without the lone prompts. Every round completed. A cell is the mean of
the two arms.

| | A (control) | B (rad0073) |
|---|---|---|
| 8 x 8K at once, last TTFT ms | 32,501 | 32,317 |
| 8x512/192 t/s; gap p95 ms | 373.0; 40.0 | 376.5; 40.3 |
| 4x4K/128 t/s; TTFT max ms | 58.6; 7,689 | 59.5; 7,548 |
| 4x4K/512 t/s; TTFT max ms | 164.5; 7,610 | 165.5; 7,541 |
| 8x4K/512 t/s; TTFT max ms | 178.7; 16,060 | 179.4; 15,997 |
| Beside 100K: gap p95 ms; decoders t/s; long TTFT ms | 1,043; 42.8; 53,023 | 1,043; 44.4; 53,797 |
| Beside 32K: gap p95 ms; decoders t/s; long TTFT ms | 827; 50.6; 15,028 | 849; 49.6; 15,369 |
| Decode only, 1 stream ms/step; t/s | 20.30; 137.6 | 20.30; 137.5 |
| Decode only, 8 streams ms/step; t/s | 36.65; 417.2 | 36.60; 413.6 |

No difference outside the spread between the two control arms (for example beside 32K: 47.1 and 54.0 t/s, long TTFT
14.55 and 15.50 s). In every beside round the long prompt finished with all four decoders still running. No KV growth
failed in any arm, so rad0073's new branch did not run live. Output text was not compared.

## Host-only cases in CI

`tools/lab/radiance/scheduler_burst.cpp` (the VTP60 host-only scheduler gate, which appends to upstream's `sched_test`
on a private copy of an attested source) gains two cases, and `radiance-build.yml` now runs the whole gate on the
source of the build it has just made, after the component tests:

- `bc_rsc18_a_growth_error_fails_only_its_request_with_that_status` (`RAD_E_DEVICE`, `RAD_E_NOMEM`);
- `bc_rsc18_a_full_pool_still_evicts_and_preempts` (`RAD_E_FULL`).

Run here on both lane builds' sources, cards hidden: with rad0073 all 9 gate cases pass; without it the first new case
fails (4 failed checks) and the other 8 pass.
