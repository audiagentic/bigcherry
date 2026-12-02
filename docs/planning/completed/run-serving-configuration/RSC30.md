---
id: RSC30
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-30T16:54:36.487499+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: L
---

# Host KV tier as a swappable cache method: bounded-writeback with prefix closure

## Description

Owner direction 2026-12-01: the host KV tier policy becomes a swappable cache method. Early copies stay, but a host copy of an entry still in VRAM must be reclaimable, so host memory mainly adds capacity. Replaces the RSC26 step 4 question of turning today's copy-everything tier on by default: that waits for this item. Agreed design: docs/design/radiance-kv-cache-methods.md.

## Steps

Done: 1. seam with behaviour unchanged. 2. bounded-writeback / overlap with prefix closure, copy pacing, reused-first admission, recorder provider (MRC09 S1), restore correctness at stock and at the shipped power setting (evidence: docs/evidence/2026-12-02-rsc30-ram-cache-fullsize). REMAINING FOR PRODUCTION QUALIFICATION (nothing else gates it): (a) soak: 8 self-contained segments, each 4 cold 138K-token primes with planted facts, enough cold pushers to exceed the VRAM pool, 4 returns with a recall check, decode stream throughout, kv-tier-verify all, at the shipped power setting; stop at first hang, fault, verify failure, swap or wrong reply. (b) explain or accept the +6 ms decode p99 (counters in progress, one run), then the final tier off against overlap B D D B at the shipped power setting for the promotion record. (c) choose host KV size, overlap size and prefix-cache TTL from the runtime rule and the memory gate on MemFree (derived, not constants). (d) remove copy-all, enable the tier in the production config, ledger event. Everything else moved to RSC31 (slot sizing, early publication A/B and stage 2, restore cap at snapshots, attribution beyond the gate, MemFree-aware sizing, arena pin, DMA transport).

## Detailed Solution & Technical Design

One mechanism enforces prefix closure and transfer safety; a method only proposes copies and reclaim. First methods: copy-all (temporary, the present behaviour, for the seam proof and the A/B) and bounded-writeback. See the design document.

## Code Samples & Guidance



## Files



## Validation

Per slice, the card-free tests listed in the design document. For slice 2, short leased GPU runs on the production 27B three-way layout: decode and prefill step times with copies running against tier off, flush stalls under pressure, distinct retained tokens against copy-all, return time to a long prefix, content verification with kv-tier-verify.

## Effort & Risk



## Standards



## Acceptance Criteria

bounded-writeback retains more distinct reachable tokens than copy-all on the same trace and host size, keeps copying early with a full host, leaves no unreachable entry, passes content verification, and shows no decode or prefill regression beyond the baseline's spread; copy-all is then removed.

## Notes

RV4911: follow-up only after existing bounded-writeback gates. Investigate common deferrable transfer admission with RHP13 via native Mover/stager and IdleTiers copy pacing, not a new scheduler or merged KV/weight state machines. Demand progress and required reclaim are mandatory. Measure PCIe contention, no lock-held waiting, reject before mutation or safely abandon. Separate replay/hardware gate; existing acceptance unchanged.

2026-12-02 status (evidence: docs/evidence/2026-12-02-rsc30-ram-cache-fullsize and docs/evidence/2026-12-02-rsc30-reply-stability). Done: copy pacing (#2020) and rad0084 histogram merged; early prefix publication stage 1 (#2016, rad0083) merged, default off, NOT yet run on cards (off against on A/B with staggered same-head arrivals, per-rank order, scheduler-hook cost, 262K check still to do). Full-size runs: restore correctness PASSED at stock and at XTX-only efficient power (6 restores, 436,352 tokens restored, 82,428 verify checks, 0 failures, 18/18 later replies identical at equal cached counts; return first token 4.0 s at 231K against about 143 s recomputed). B D D B (reuse-pressure-72, verify off): returning conversations first token 60 s -> 1.25 s median, tokens recomputed 984,267 -> 20,811, decode step p50 28.39 -> 28.11 ms, p95 inside spread, p99 42.5 -> 48.9 ms (about +6 ms, repeats in both on arms; cause not shown: records keep only p50/p95/p99, attribution design in the evidence page, needs a split histogram by copy/restore in flight). Limit found: 72 snapshot slots (max-num-seqs x (retention ladder + 1)) cap which conversations are resumable, probably also in production with the tier off; slot sizing from memory not designed. Reply differences seen during these runs were NOT caused by the tier (see PWR12 and the reply-stability evidence). Not done: soak (60 prompts >= 130K beside continuous decode, verify all), attribution run, slot sizing, copy-all removal, production default-on.

2026-12-02 closed by owner decision after enabling in production (bc-radiance 2041.6.0: rad0076, 0078-0083 promoted; the 27B configs with measured slot bytes use host-kv auto, overlap and early prefix publication; evidence docs/evidence/2026-12-02-rsc30-production-enable). Accepted gaps, moved to RSC31 and PWR19 or recorded: decode p99 about 6 ms longer with the tier (cause not shown; counters in rad0086, experimental); the soak was scaled (58K-token pool, 600 returns, 0 failures), not the 98 GiB size; the tier was never run to completion above 61,440 MiB; early publication had a single quick on/off check only; copy-all is still in the code (removal in RSC31); admission uses MemAvailable (a start swapped 2,208 MiB of idle memory); restore was verified at 231K tokens at stock and XTX-only power, not at the shipped R9700 setting; bf16, fp8 and Flash-Next configs stay tier-off.

## Change Log

- 2026-11-30T16:54:36.487499+00:00 (created-by): Created by agent
- 2026-11-30T16:54:50.895878+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria

## Reviews

- RV4911
- 2026-12-02T00:42:25.754238+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:13:05.408251+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:30:16.899639+00:00 (updated-by): Updated: section:steps
- 2026-12-02T08:25:48.400842+00:00 (updated-by): Updated: section:notes
- 2026-12-02T08:25:53.480801+00:00 (state-transition): State: pending → completed
