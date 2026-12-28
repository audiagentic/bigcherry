# rad0073_growth_error_status

## Summary

When a running request asks for more KV, the scheduler treated any refusal as a full pool: it evicted cached prefixes,
preempted the newest request and, when nothing was left, failed the request as KV exhausted. `KVManager::ensure` also
returns the error of the loan recall from the expert slab (a device error where the cache lends), which was lost that
way. Now only `RAD_E_FULL` is pressure. Any other status fails that request with that status and takes nothing from the
cache or from another request, as admission already does. The success path and the full-pool path are unchanged.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-Next-Flash FP8 IQ4R MoE (flashnext-4gpu: gfx1201 engine, gfx1100 pair head helper, gfx1030 tail helper).
Mechanics: engines/radiance/patches/rad0073_growth_error_status/tests/test_radiance_rad0073.py; asserting sched_test case fails before and passes after, with the sched, mem, kv_window and paging_fence tests passing (host build, run by hand); managed lane build with experiment growth-error-status.
Activation: docs/evidence/2026-11-29-rsc18-growth-error/README.md: the new branch is exercised by the injected-error scheduler case only; no loan recall failed in a live arm.
Identity: one condition in the running loop: the success path and the full-pool path are unchanged; no kernel, allocation or sampling code changes.
A/B: docs/evidence/2026-11-29-rsc18-growth-error: same-day mirrored flashnext-4gpu pairs level at 1, 6 and 8 streams and 2K to 32K first token.
