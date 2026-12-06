---
id: RUM27
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-05T13:19:56.448221+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: M
---

# Radiance 2.5.0 bump: hardware bring-up, Flash-Next parity and open findings

## Description

Move the pin from 2.4.1 to 2.5.0 (PR 2241). Build, CPU smoke, kernel self-tests and four model starts passed. Flash-Next parity against a same-session local 2.4.1 build fails the gate by small margins; the cause is to be found before the pin merges.

## Steps

- [x] pin-bump gates (compile, lane build, CPU smoke)
- [x] Kernel self-tests and four model starts
- [x] Parity margins investigated; owner accepted them for this release; the cause is RUM28
- [x] Rebuild with the gfx1201 helper fix and repeat parity
- [x] Merge, release (bc-radiance 2050.0.0), install, Gate E
- [x] Archive rad0061 unchanged (did not apply); rad0096 archived
- [x] Compile the re-fitted diagnostics rad0077, rad0086, rad0090
- [x] Self-test failures that predate 2.5.0 moved to RUM30

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

docs/evidence/2026-12-05-radiance-250-gpu-gates (build, self-tests, four starts, parity), Gate E record in docs/evidence/2026-11-24-gate-e-runs, and a compile of the three re-fitted diagnostic patches.

## Effort & Risk



## Standards



## Acceptance Criteria

- 2.5.0 is pinned, released, installed and through Gate E.
- Every patch broken by the pin is re-fitted and compiles, or is archived.
- Open findings each have an owning item.

## Notes

2026-12-06 parity, 2.5.0 against local 2.4.1, two launches each, same session: prefill doc -0.1%, long7 -1.2%, long8 -1.0%; TTFT cold +0.8%, 8 sessions +0.7%; 8-session ms/step +2.5% (allowance 2.4, with 2.1% more tokens per step); other decode ms/step 1 stream -0.1%, 6 streams -1.5%, long +0.9 to +1.3%.

Open findings: five libr3 self-test failures also present on 2.4.1 (moe_gemm_mxfp4a8 exceptional tokens x2; attn_decode_h128 gqa16_i8, gqa16_bf16kv, gqa8_bf16kv verify rows); moe_gemm_iqr not testable in libr3. DeepSeek IQ2 needle prompt (about 700 tokens) took 31.7 s to first token, no 2.4 timing. 27B TP3 was started on power profile stock, not efficient. Upstream rows replacing the fused rows rad0049 added are not card-compared.

2026-12-06: rad0077, rad0086 and rad0090 re-fitted to 2.5.0 (all apply in their experiment selections; not compiled). rad0096 archived (ABI 46 lab fixture bridge). Still open: rad0061_iq8r_f32_scale (diagnostic, in no selection) does not apply.

2026-12-06 repeat parity (rebuilt, second pair control first) fails the same way: long8 prefill -1.0/-1.3%, cold TTFT +0.8/+1.2% (about +100 ms on 10 s; 10.10-10.21 s against 10.02-10.09 s), 8-session TTFT +0.7/+0.9%; long7 prefill is noise; decode level. Not the cause: kernel selection (same row for all 334 questions), engine kernel time per call, MoE device code, helper stages, startup memory plan. Not found: the host-side share (2.5.0 rewrites much of core/sched; there is no per-step host trace). The gate is unchanged; accepting the margin or bisecting with temporary per-step host timestamps is the owner's decision.

2026-12-06: owner accepted the parity margin (option A) and the pin merges with it; finding the loss is RUM28. The gate and its allowances are unchanged. rad0061 (diagnostic, in no selection) still does not apply.

2026-12-06 closure: lane builds of stock with the tier-offload (rad0086, rad0090) and tier-karg-shadow (rad0077) selections succeeded on 2.5.0, and each patch's symbols are present in the built source. Owners of what stays open: parity margin RUM28; libr3 self-test failures and moe_gemm_iqr testability RUM30; DeepSeek first-token timing RUM17; upstream rows against the fused rows of rad0049 RUM32.

## Change Log

- 2026-12-05T13:19:56.448221+00:00 (created-by): Created by agent
- 2026-12-05T13:20:12.047082+00:00 (updated-by): Updated: section:description, section:steps, section:notes
- 2026-12-05T13:30:44.371460+00:00 (updated-by): Updated: section:notes
- 2026-12-05T14:37:32.278214+00:00 (updated-by): Updated: section:notes
- 2026-12-05T20:53:28.811876+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:04:16.309166+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-12-05T23:58:05.304099+00:00 (updated-by): Updated: section:steps
- 2026-12-06T01:09:32.743427+00:00 (updated-by): Updated: section:steps
- 2026-12-06T01:09:37.916714+00:00 (updated-by): Updated: section:notes
- 2026-12-06T01:09:43.069939+00:00 (state-transition): State: pending → completed
