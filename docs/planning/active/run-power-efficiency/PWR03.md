---
id: PWR03
order: 0
plan: run-power-efficiency
state: pending
created-at: '2026-10-27T02:15:48.543469+00:00'
breadth: ''
skill: basic
created-by: agent
priority: P3
work: S
---

# CPU power: intel_pstate EPP and C-state residency on the serving host

## Description

**Later.** Set aside on 27 November 2026. Waits for a measured CPU energy cost and the owner's permission to change the host. Open, but nobody works on it now.

Check the CPU frequency driver mode and energy-performance preference and whether idle cores reach deep C-states, at idle and while serving. The helper lane threads' yield loops block C-states during bursts (RAD25/RAD26 remove them), so measure before and after those. Host checks belong in the tooling's start-up environment check with a warning, per the owner's 'check the host and warn' rule.

## Steps

1. Read cpufreq/amd_pstate status, EPP, cpuidle residency (idle, decode).
2. Try EPP settings with a decode/prefill A/B.
3. Add the chosen expectation to the start-up host check.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

C-state residency and package power recorded; any setting change has an A/B with no regression.

## Effort & Risk



## Standards



## Acceptance Criteria

Current native CPU affinity and EPP/idle residency verified, phase energy and throughput; one-variable authorized host experiments with original-state restoration and no quality/build/inference regression. No implicit CPU writes from GPU lease.

## Notes

Depends on PWR01 for the baseline; most useful after RAD25.

2026-10-27 correction: the serving host's CPU is an Intel Core i7-12700KF (intel_pstate, governor powersave, EPP balance_performance), not AMD: amd_pstate does not apply and HSA_ENABLE_MWAITX (AMD MWAITX instruction) cannot help. Test EPP (balance_performance vs balance_power/performance) and C-state residency (/sys/devices/system/cpu/cpu*/cpuidle) with package RAPL power (PWR01 harness) at idle/decode/prefill.

2026-10-27 owner rule: nothing CPU-vendor specific without a hardware switch. Use the generic cpufreq energy_performance_preference (present for intel_pstate and amd-pstate) and cpuidle residency; efficiency cores are found generically (cpu_capacity asymmetry, else the hybrid PMU) and the E-core A/B skips hosts without them (pwr03-ecore-ab.sh).

2026-11-04 harness (pwr03-ecore-ab.sh, idle diagnosis with helpers on efficiency cores) archived as experiments/radiance/PWR03-pwr03-cpu-placement/change.patch. No result recorded. Depends on RAD26 for CPU-state comparison.

RECONCILED 2026-11-10 (gateway audit): the automatic efficiency-core placement of the helpers' small-lane threads is DELIVERED and measured (PR #448: ~30 W lower CPU package power at unchanged speed; component description ~77 -> 42 W decode, 83 -> 52 W prefill; moe-remote worker_cpu.h, helper_common.cpu.affinity = auto). The experiment-register line saying there is no result conflates it with the whole-process pinning experiment. Still open here: intel_pstate EPP/governor (this host: powersave + balance_performance, the engine's startup report flags the governor), C-state residency, and the remaining CPU busy waits. Engine-side E-core avoidance (runs/rad49-engine-pcores) showed no consistent speed gain and is unshipped.

2026-11-25: keep delivered helper small-lane E-core placement #448; measure actual native affinity and remaining CPU EPP/package residency/RAPL under matched idle/decode/prefill. Extend research to supported package power limits PL1/PL2 and build energy if host owner authorizes; host-wide controller/lease separate from GPU policy. RAD25/26 own busy-wait implementation. CPU remains observe-only in GPU transaction.

2026-11-27 consolidation (deferred): Re-enter only if PWR01 shows material CPU package energy or latency opportunity and host owner authorizes a separate lease. Preserve affinity research and original settings. All earlier results remain historical; see power-session-closeout inventory.

2026-11-30 dependency correction (RAD25 RV4787): RAD25 is a measured NO-GO for the tested blocking completion mechanism and no longer a prerequisite to CPU energy work. On re-entry, use the existing PWR01 baseline and actual current affinity/wake path; compare a different wake implementation only if independently justified. Existing host authorization, measurement and restoration re-entry gates remain unchanged.

## Change Log

- 2026-10-27T02:15:48.543469+00:00 (created-by): Created by agent
- 2026-10-27T08:23:38.621255+00:00 (updated-by): Updated: section:title, section:notes
- 2026-10-27T11:53:12.335444+00:00 (updated-by): Updated: section:notes
- 2026-11-04T06:15:53.149502+00:00 (updated-by): Updated: section:notes
- 2026-11-10T13:13:11.280087+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4583
- 2026-11-25T01:05:40.857271+00:00 (updated-by): Updated: section:notes, section:acceptance_criteria
- RV4689
- 2026-11-26T23:16:34.651713+00:00 (updated-by): Updated: section:notes
- 2026-11-26T23:18:59.441414+00:00 (state-transition): State: pending → deferred
- 2026-11-30T00:45:59.297695+00:00 (updated-by): Updated: section:notes
- 2026-12-28T03:24:18.563634+00:00 (state-transition): State: deferred → pending
