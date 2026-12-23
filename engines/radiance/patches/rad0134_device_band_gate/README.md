# rad0134_device_band_gate

## Summary

Before loading weights, device serving refuses a reference kernel in any selected device band and a host fallback forced by missing device coverage.

## Outcome

Validated on the promotion evidence below.

## Detail

KSR09 checks the planned execution site for each band before loading weights. See [the behaviour and validation record](SUMMARY.md).

### Promotion record

Tier: profile-evidence

KSR09 step 2, Radiance 2.12.0, serving-core build 9dc47d576039089d52bada07eaa14a10 at 873f6bd1e. The earlier 27B control used experiment device-band-gate, build c70e81fb541919ad952aea2c085dcc03.

Model: Flash-Next on R9700 (flashnext-r9700), Qwen4 IQ8R on two XTX cards (qwen4-tp2-xtx-iq8r).
Model: Qwen3.8 27B IQ8R with DFlash, qwen27b-2xtx, BF16 keys and INT8 values.
Model: Glimmer 15 TP2 XTX IQ8R and NemoChonk Nano TP3, declaration audit in #3543.

Mechanics: The pin test applies the patch twice and checks the call after planning and before weight load. In the HOST build the 83 declaration cases passed 1179 checks and 133 placement cases passed 52262 checks. The CPU end-to-end suite passed 75 cases with four skips for hardware or external weights. The unmodified declaration suite passed 1157 checks in 81 cases.
Activation: device_placement_checks_every_band_and_reports_the_missing_shape passes the upstream check, then observes RAD_E_NOKERNEL at rank 2 for gemm M > 64. The explicit debug option warns and continues. device_band_gate_uses_the_actual_host_decision runs the planner with both real and reference host rows, allowing the requested disk gather and refusing the same real host kernel when the missing device row forces RAM execution onto the CPU.
Identity: No kernel, graph or placement choice changes. Both owners reached running, answered 4 to a temperature-zero request for 2 + 2 and stopped cleanly. Flash-Next resolved its 47.68 GiB n-gram table to disk as requested on the R9700 (54 prompt tokens, 28 completion). This test set host-pool-mib to 49152 in a temporary copy. Qwen4 TP2 resolved its 19.07 GiB table to RAM and copied it to pinned memory read by the XTX pair (36 prompt tokens, 17 completion). The qwen27b-2xtx owner reached running and advertised qwen27b after its startup canary. No numerical or throughput claim.
No-regression: #3543 checked 42 rank declarations across shipped layouts on XTX and R9700, local layouts and six of seven candidates. No device reference band or missing device operation with a real host row. The declaration tool refused the cache type of candidate nemochonk-r9700-1m-bf16i8. Helpers declare no graph.
A/B: Unmodified flashnext-r9700 failed before the gate on both installed 2120.6.4 and the corrected build. BC_CFG_ADMISSION_REFUSED reported 25.17 GiB left after the 332 MiB cache for an expert floor of 50.30 GiB. The temporary host pool override above preserved disk placement. Under exclusive GPU leases the 27B BF16/I8 control started on the XTX pair. Omitting libr3d-bc failed owner topology admission. Starting the experimental engine directly with the same omission returned 1 before weight load with 48 misses agreed on by both ranks, 16 each for attn_paged, kv_store and qk_norm_rope_gate_kv_store. This is the existing unresolved-band refusal. The new mixed-band and forced-host paths were exercised separately in the engine unit tests.
