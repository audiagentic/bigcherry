---
id: RHP09
order: 20
plan: patching-radiance-heat-placement
state: pending
created-at: '2026-10-31T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: M
---

# Derived runtime defaults, shared calibration and critical-path cost model

## Description

Absorbs RCS10 shared measurement/default/cache integration. Preserve native device/resource admission and one existing calibration schema/store. RSC27 independently owns ordinary nonblocking live-traffic first-start collection for REL01; no synthetic sweep or broader tuning required for that gate. RHP16 owns guarded online policy and adaptation. RSC23/24/25 retain current release-specific data, init and duration obligations; RSC29 follows 2.4 baseline. Derive what can be derived, measure only unknowns, explicit overrides and reasons; preserve original held-out cost-model targets.

## Steps

1. Reconfirm exact current Radiance source/ABI, recipe and RUM migration state; the 1.14.0/protocol-v19 references in historical notes are not the calibration target. Bind discovery to stable physical device identity and current native owner/resource admission receipts.
2. Write the protocol, experiment or collector against current source; preserve one shared calibration schema/store and existing run-record integration. Card-free tests precede any GPU measurement, which requires the exclusive gpu lease.

## Detailed Solution & Technical Design

Extend existing topology/cost calibration, not new solver/store: measure per-format, row bucket, phase, device BDF and link contention domain; local VRAM/host streaming, remote compute + activation handoff + combine, demand staging, migration and queue/critical-path costs. Use existing RHP09 calibration identity and RHP16 policy replay; estimate layer max/barrier and co-occurrence from bounded sampled route records, not summed expert time. Reserve capacity from native plan (RSC29); distinguish pinned host physical charge from logical weight bytes and migration overlap. Validate 2x gfx1100 engine + gfx1201/gfx1030 helpers against TP2 and R9700-engine controls; no fixed rank order or tail assumption.

## Code Samples & Guidance



## Files



## Validation

Card-free: synthetic PCI graphs, missing device, shared uplink, budget overflow, cache keys. Hardware: link repeatability within 10% idle; calibration picks today's W4H2 + 32-row configuration for XTX decode unless measurement says otherwise; predictor within 10% p50 / 20% p95 of held-out 24-row decode and 2048-row prefill layer completions; last-helper prediction correct on >=80% of well-separated cases.

Held-out phase/row/topology prediction and uncertainty bounds; no move when unsupported or uncertainty exceeds gain. Record measured H2D/D2H contention with KV and TP traffic, actual bytes and critical path; leave automatic policy disabled until RHP12.

## Effort & Risk

Depends on: RAD23. Added by the 2026-10-31 GPT review of this plan.

## Standards



## Acceptance Criteria

Cards, links and kernel costs are measured automatically on any supported layout; a known topology is a cache hit (<0.5 s); the predictor meets its held-out targets; no change to serving behaviour until RHP04 stage 3 uses it.

Transferred RHP07: measured per-tier expert-row compute/transfer/queue cost, actual usable capacity after trunk/KV/reserves and shared uplink contention, topology descriptor from discovered devices/links not fixed device rank. Retain held-out predictor, cache identity and lower-bound gain gates; native replay for invariants, measured traces for performance. Conditional CPU miss/host-cache and cross-tier actuation remain deferred RHP13; no separate allocator or simulator.

Transferred RCS10: audit actual model/flags/device/shape-derived lane capacity versus actual_rows, row crossover and kernel choice, MTP/prefill/ubatch/slots/queue, memory/KV/host-pool/checkpoint/ngram budgets via existing native admission. Native typed YAML overrides only for actual choice, explain derived/override/skip and redundant override check, no hand-coded models, no getenv knobs. Derive classes from max sequences x (1+draft depth) with capacity/overflow bounds, actual_rows published before sequence; 4-row in 24-row lane within ~3% of 4-row helper time; no extra armed queue/poll. Preserve RAD12 four-class no-go and prior promoted RT128 evidence; only change on measured opportunity. Deterministic seeded shape/route replay (heat when present), optional bounded seconds/hard-cap calibration using existing helper replay, no extra engine/server or mandatory blocking ordinary start. Exact model/container/build/arch/topology/provider/control evidence validity, reuse existing store and inspect/clear/record hit or fresh, second start cache hit <0.5s or explicit reason; stale/incompatible fail closed. Flash-Next matched lane A/B within noise or better, second unseen synthetic shape without hand config, output identity, no unqualified default change.

Retained original measurement: stable device identity/arch/backend/usable expert budget and PCIe path, measured link bandwidth and contention groups, concurrent size sweep 4KiB-21MiB (one card, two XTX, XTX+engine, tail+XTX, BAR push+GPU read where relevant and safe); p50/p95; reuse HL02 and real helper stage act/GEMM/write/queue/wake. Separate GPU-event and host-observed timing, piecewise serial + max rank critical path, no cross-clock subtraction. Default-on bounded calibration with opt-out per owner, defer if resources unavailable, no blocking ordinary RSC27 start. Held-out original p50 10%/p95 20% and last-helper >=80%, repeatability and cache budgets unchanged; preserve declared role/memory/capability constraints.

Held-out phase/row/topology prediction and uncertainty bounds; no move when unsupported or uncertainty exceeds gain. Record measured H2D/D2H contention with KV and TP traffic, actual bytes and critical path; leave automatic policy disabled until RHP12.

## Notes

Supersedes RPL01 (patching-runtime-placement). Budgets: cache hit <0.5 s, changed link 3-8 s, new GPU/kernel 5-15 s, cold first start 10-30 s cap. Plan source: GPT staged plan 2026-11-01.

2026-11-22 final BCOP authority reconciliation (BCOP118 BCOP30 BCOP32 BCOP33): RPL01's Phase-B additive placement score is invalid under overlapping compute/copy/wait. RHP09 remains the one Radiance topology and calibration authority: physical link identity, current ABI, measured engine/helper critical-path completion and real available VRAM, held-out predictions, cross-clock and no-P2P refusal. Consume existing QFP46/producer traces where applicable, never synthesize missing counters or build another generic runtime placement scorer; RHP04 owns actuation. Original source and reviewed decisions: docs/evidence/2026-11-22-bcop-final-disposition/README.md

2026-11-29, from superseded RHP04: the remaining measured cost-model work (apply a move only when the predicted gain's lower bound is above zero, and measured gain exceeds paired noise) belongs here; regression gates stay in RHP12 and allocator consolidation in RHP13.

2026-11-30 RV4821: RHP07 topology/tier costs transfer here; RHP16 controls and RHP13 deferred cross-tier actuation. RSC27 owns ordinary first-start calibration; RCS10 tune reuse. No pre-start GPU run forced by this consolidation.

2026-11-30 RV4862: measured per-layer link/consumer cost for RAD49 residual belongs here, reuse ENG01 actual wait/compute/transport and current histogram telemetry; RHP16 owns policy effect and RAD23 sole reduction choice, no second calibration store. RHP13 deferred.

2026-11-30 RV4889: RCS10 superseded here; original three layers and RAD12/RAD14 requirements retained in archive. Native admission authoritative, RSC27 live-traffic first start remains separate (auto_calibrate/ingest caller still absent in inspected source); RHP16 owns optional idle-only hysteresis/change-budget adaptation. No new cache, tuning framework or release prerequisite. Preserve prior P0 priority.

Original scope before consolidation (historical):


Owns measurement and cost-model validity for every layout; RCS10 owns default-on start-up integration and the tune cache, on one shared calibration schema and implementation. Discovery: stable logical device identity, architecture, usable expert budget after explicit reserves, eligible backends (engines/radiance/archs.toml), PCIe path, negotiated and measured link bandwidth, contention groups (extend tools/lab/radiance/host-link-bw.hip with concurrent and size-sweep measurements: one card, two XTX together, XTX + engine, tail + XTX, CPU BAR pushes + GPU reads; 4 KiB-21 MiB; p50/p95). Calibration per device, kernel variant and row/route bucket from replayed requests (replay-kernel-time.sh, --replay-sweep), helper stage times (act, gemm, write, queue/wake), separately GPU event time and host-observed completion. Cost model: piecewise, interpretable, layer completion = serial part + max over engine and helpers, built from engine-side timestamps (never cross-clock subtraction). Calibration on by default with an opt-out (owner decision 2026-11-01); it defers GPU work while another holder has the agent-lease gpu lease. Layouts keep declared constraints (roles or role preferences, inclusion/exclusion, memory caps, capability requirements); performance policy (head/tail shares, fixed ratios) becomes derived.

### Original Steps

1. Reconfirm exact current Radiance source/ABI, recipe and RUM migration state; the 1.14.0/protocol-v19 references in historical notes are not the calibration target. Bind discovery to stable physical device identity and current native owner/resource admission receipts.
2. Write the protocol, experiment or collector against current source; preserve one shared calibration schema/store and existing run-record integration. Card-free tests precede any GPU measurement, which requires the exclusive gpu lease.

## Change Log

- 2026-11-01T22:51:30.189099+00:00 (updated-by): Updated: section:title, order=20, section:description, section:validation, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:47.166041+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4242
- 2026-11-20T02:32:00.345179+00:00 (updated-by): Updated: section:steps
- 2026-11-22T06:45:58.779822+00:00 (updated-by): Updated: section:notes
- 2026-11-29T00:57:44.012397+00:00 (updated-by): Updated: section:notes
- RV4821
- 2026-11-30T01:58:00.050511+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:00:31.667403+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:51:13.488341+00:00 (updated-by): Updated: section:notes
- RV4889
- 2026-11-30T04:57:48.699705+00:00 (updated-by): Updated: section:title, section:description, priority='P0'
- 2026-11-30T04:57:56.427316+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:58:04.402399+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:03:42.276615+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:04:18.952833+00:00 (updated-by): Updated: section:notes
- RV4905
- 2026-12-02T00:34:58.585884+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
