---
id: RSC54
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-24T01:15:59.607083+00:00'
breadth: ''
skill: ''
created-by: bigcherry-4
priority: P1
work: S
---

# Helper prequeue=auto must fall back, never exit, when the weight tables cannot be claimed

## Description

Found 2026-12-23 while adding a helper card to the Qwen4 IQ8R tensor-parallel layout (radiance 2.12.0 based build): with the default handoff.prequeue=auto the helper qualifies, the weight-table claim returns -16 (RAD_E_STATE), the helper logs 'native prequeue refused on a qualifying helper', raises the fault and the engine never starts. auto promises the stock path otherwise. The new Qwen4 helper configs state prequeue off; this item removes the need for that.

## Steps



## Detailed Solution & Technical Design

moe_remote_gpu.h Runner::prepare_prequeue answers three ways instead of bool:
```
for each small lane served:
    check, bind inert, warm step, claim_device_weight_tables
    any failure up to and including the claim:   # nothing is owned yet for this lane; the stock path rebinds each step
        log 'prequeue not used on lane N: <step> (rc)'; leave the lane on the stock path; continue
    claim taken, then any later step fails:       # the tables are device-owned and cannot be given back
        return fault
    else: lane uses prequeue
return on (>= 1 lane) or not_used
```
r3_moe_worker.cpp: only fault raises the helper fault; not_used logs one line and serving goes on. retarget_prequeue and the step path already act per lane (native_prequeue(lane)).

## Code Samples & Guidance



## Files



## Validation

Smallest disproving test: start qwen4-tp2-xtx-iq8r-r9700-helper with prequeue auto on the fixed build. It must serve, log the reason once per lane, and give the same greedy replies as prequeue off. A CPU test drives the three outcomes (refused claim: stock, no fault; failure after a claim: fault). One shipped layout that takes prequeue today (find it in a current engine log) still logs 'native prequeue on'.

## Effort & Risk



## Standards



## Acceptance Criteria

A refused claim never stops the engine; the log names the lane and the step that refused; layouts that use prequeue today still do; the reason the Qwen4 IQ8R helper claim returns -16 is recorded here (a defect of its own if the claim should have worked).

## Notes

2026-12-24: built and run. A refused claim no longer stops the start (`qwen4-tp2-xtx-iq8r-r9700-helper` serves with
prequeue on auto, both lanes on the stock path). The -16 is "a table that is not settled": `checked 0, n 128, mirror 0,
device 1, carved 1`, a table no op had issued by the end of the warm step. Open: which op owns it and why it does not run
there. IQR helpers now prequeue (docs/evidence/2026-12-24-qwen4-helper-prequeue).

Recorded first as RSC49; renumbered because another item holds that ID. (Built and run since; see below.)

2026-12-25, closed. A refused claim no longer stops a start (#3704), and the cause of the -16 is found and fixed (#3711). The late start of the large lanes beside armed small lanes is not part of this item's goal; the lanes are the subject of RSC57 and RSC56 section 15.

## Change Log

- 2026-12-24T01:15:59.607083+00:00 (created-by): Created by bigcherry-4
- 2026-12-24T01:16:06.996122+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes

2026-12-24: the unissued table is the unfused gate/up projection; it may now be claimed and TP2 IQ8R prequeues. Open:
with 32-row steps (large lanes, not pre-queued) the large lanes start about 250 us late while the small lanes are armed,
and eight clients are slower than with prequeue off (docs/evidence/2026-12-24-qwen4-helper-prequeue).
- 2026-12-25T10:19:10.092067+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.190450+00:00 (state-transition): State: pending → completed
