# rad0134_device_band_gate

## Summary

Before loading weights, device serving refuses a reference kernel in any selected device band and a host fallback forced by missing device coverage.

## Outcome

Validated on the promotion evidence below.

## Detail

KSR09 checks the planned execution site for each band before loading weights. See [the behaviour and validation record](SUMMARY.md).

### Promotion record

Tier: profile-evidence

KSR09 step 2, Radiance 2.12.0, experiment device-band-gate, build c70e81fb541919ad952aea2c085dcc03.

Model: Qwen3.8 27B IQ8R with DFlash, qwen27b-2xtx, BF16 keys and INT8 values.
Model: Glimmer 15 TP2 XTX IQ8R and NemoChonk Nano TP3, declaration audit in #3543.

Mechanics: The pin test applies the patch twice and checks the call after planning and before weight load. In the HOST build the 83 declaration cases passed 1181 checks and 133 placement cases passed 53074 checks. The unmodified declaration suite passed 1157 checks in 81 cases.
Activation: device_placement_checks_every_band_and_reports_the_missing_shape passes the upstream check, then observes RAD_E_NOKERNEL at rank 2 for gemm M > 64. The explicit debug option warns and continues. device_band_gate_uses_the_actual_host_decision runs the planner twice, allowing the requested disk gather and refusing the same real host kernel when the missing device row forces RAM execution onto the CPU.
Identity: No kernel, graph or placement choice changes. The qwen27b-2xtx owner reached running and advertised qwen27b after its startup canary. No numerical or throughput claim.
No-regression: #3543 checked 42 rank declarations across shipped layouts on XTX and R9700, local layouts and six of seven candidates. No device reference band or missing device operation with a real host row. The declaration tool refused the cache type of candidate nemochonk-r9700-1m-bf16i8. Helpers declare no graph.
A/B: Under exclusive GPU leases the 27B BF16/I8 control started on the XTX pair. Omitting libr3d-bc failed owner topology admission. Starting the experimental engine directly with the same omission returned 1 before weight load with 48 misses agreed on by both ranks, 16 each for attn_paged, kv_store and qk_norm_rope_gate_kv_store. This is the existing unresolved-band refusal. The new mixed-band and forced-host paths were exercised separately in the engine unit tests.
