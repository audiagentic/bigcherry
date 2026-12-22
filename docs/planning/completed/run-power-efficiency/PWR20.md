---
id: PWR20
order: 0
plan: run-power-efficiency
state: completed
created-at: '2026-12-20T04:26:25.551485+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
work: S
---

# Check what the efficient power profile costs on Qwen4 decode, and pick its profile

## Description

On 2090.34.0 Qwen4 IQ8R on the two gfx1100 cards takes 10.97 ms a decode step at the stock power profile and 11.96 ms at the default efficient profile (9% on one stream, 7% on four; one run per arm). The 27B measurement found 2-4%. Ordinary starts apply efficient, Gate E starts at stock. Evidence: docs/evidence/2026-12-20-qwen4-power-profile/.

## Steps

1. Repeat stock and efficient interleaved on one stored plan, with board power from amd-smi. 2. If the cost holds, decide whether Qwen4 configs keep efficient (energy per token) or name another profile; the decision is the owner's.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Interleaved runs with separated ranges, and power readings for both profiles.

## Effort & Risk



## Standards



## Acceptance Criteria

Cost and power saving recorded for Qwen4, and each shipped Qwen4 config's profile decided.

## Notes

2026-12-22 (AEDT) measured on 2.12, ABBA with board power (docs/evidence/2026-12-22-qwen4-power-profile-212): efficient is 7 to 8% slower in decode and prefill and draws about 35% less power across the four boards. Left open: the user's choice of profile for the shipped Qwen4 configs.

2026-12-22 (AEDT) decided by the user: efficient, for Qwen4. No shipped qwen4 config names a power profile, so each takes the work root's default, which is efficient where the host's power-profiles.yaml says so (a fresh work root offers stock only). No config change. Completed.

## Change Log

- 2026-12-20T04:26:25.551485+00:00 (created-by): Created by agent
- 2026-12-20T04:26:36.183945+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T06:28:44.524304+00:00 (updated-by): Updated: section:notes
- 2026-12-22T06:34:11.544976+00:00 (updated-by): Updated: section:notes
- 2026-12-22T06:34:11.661171+00:00 (state-transition): State: pending → completed
