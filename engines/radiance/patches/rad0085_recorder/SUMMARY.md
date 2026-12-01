# rad0085_recorder — MRC09

**State:** Experimental only; host-only card-free composition verified. GPU
performance qualification is outstanding.

Managed native integration of the typed recorder from
`engines/radiance/components/recorder`. The patch is selected exclusively by
`experiment.tier-offload` after rad0084. The fixed-declaration registry and
providers are constructed and frozen before the model is ready and remain
owned by that model's serving lifecycle. Its process generation and sanitized
served-model identity come from the engine, not an HTTP request.

`GET /admin/recorder/snapshot` is model-directed, guarded like other admin
routes, never wakes a parked model, never reuses a cached `/sessions`
response, and returns `Cache-Control: no-store`. There is no background
collector, timer, scheduler-step hook or per-request worker thread.

The host-KV provider always registers, reads rank 0 only, reports
`host_on=false` with zeros when disabled, and includes capped *ticks* under
`paced_ticks` and issued *entries* by idle/prefill/decode/unknown/flush
step kind. `host_bytes` and `copy_ns_max` are gauges. Scheduler step counts
and queue gauges use `Scheduler::observed_metrics()`, which reads published
state; histogram bins stay on `/stats` and are not projected as v1 metrics.

The recorder's maximum JSON size is computed from immutable declarations.
No unsupported transport or owner byte ceiling is imposed. Native and Python
wire-contract tests, keyed-HTTP and Front routing tests, build-input tests,
and package/recipe selection tests are card-free; see the designated S1b
report for commands and results. GPU throughput and prefill/decode
non-regression must be measured before promotion.
