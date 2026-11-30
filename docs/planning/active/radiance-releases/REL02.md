---
id: REL02
order: 0
plan: radiance-releases
state: pending
created-at: '2026-11-30T00:08:47.380009+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P2
---

# Radiance 2.4.x release tracker (draft; the bump starts when the owner chooses)

## Description

Draft prepared at the owner's question of 2026-11-30. Preparing it starts nothing: work stays on REL01 (2.3) until the owner chooses to bump.

Target: the newest 2.4.x tag at the time of the bump. Seen 2026-11-30: v2.4.0, v2.4.1. From the commit titles only (not triaged, not measured): 459 files changed from 2.3.0 to 2.4.1. Possibly relevant to our setups: libhalo takes gfx1100 and IQR/IQ8R prefill and decode changes; libr3d sample_topk and paged MLA prefill; 'mem: give up KV nothing can hit'; 'sched: snapshot a chat prompt's linear state where its history ends'; 'engine: keep the heat engine swapping behind staged prefill passes'; 'plugin: build a band table from the plugins that can win a band'. v2.4.1 changes tests/mem_test.cpp among others; earlier reading: a KV stream residency and counter reset after park and restore. tierexec.cpp at 2.4.1 keeps the copy kernel lookup lines our rad0076 addresses.

**Moved already:** RSC28 RAM offload with RDNA2 (owner, 2026-11-30).

**Carry candidates**, decided at the bump, not yet in this release: PWR17; VTP63; RHP16 apart from first-run calibration; model download and tuning help (RSC24); any REL01 line left incomplete.

## Steps

1. pin-triage on the target tag (read only, no pin move). 2. Record drift and overlap with REL01 work, especially KV memory and park/restore changes against RSC26 and RSC27's placement changes. 3. Owner chooses to bump. 4. Carry over, close REL01, pin-bump.

## Detailed Solution & Technical Design

Before the bump: run the read-only pin-triage against the target tag; list which managed patches and components drift and which 2.4 changes replace work of ours (retired patches are archived). At the bump: move the chosen REL01 lines here with reasons, then run pin-bump.

## Code Samples & Guidance



## Files



## Validation

Each carried line has a reason; the triage report is recorded.

## Effort & Risk



## Standards



## Acceptance Criteria

The owner can decide to bump from the triage and the carried list.

## Notes



## Change Log

- 2026-11-30T00:08:47.380009+00:00 (created-by): Created by agent
- 2026-11-30T00:08:59.974021+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
