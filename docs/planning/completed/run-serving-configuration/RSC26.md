---
id: RSC26
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-29T23:35:27.767892+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# RAM offload and restore of conversation KV on mixed cards (gfx1100 + gfx1201), verified and safe to enable

## Description

Owner 2026-11-30: fix RAM offload for mixed card types; keep RDNA2 (gfx1030) in mind in the design, but its testing and support are RSC28 (next bump). In the 2.3 release by owner direction (REL01). State: upstream 2.3.0 turns the host and disk KV tiers off on the mixed gfx1100 + gfx1201 config; rad0076 (experimental) resolves the copy kernels per rank's card and gave real restores (a 57K-token return took 2.3 s against 24.8 s recomputed); one GPU hang and one queue fault with the tier on beside a decoding request at efficient power, cause open; one later reply differed at an equal cached count; no block checksum has run (docs/evidence/2026-11-30-rsc21-tier-restore). v2.4.1's tierexec.cpp has the same lookup lines at 55-56.

## Steps

1. Configurable verification that restored blocks equal the originals, reachable through bc-serve. 2. Short-timer, small-context restore test per supported rank layout. 3. Explain the reply difference. 4. Hang investigation: needs the owner's approval before any reproduction. 5. RDNA2: confirm what KV a gfx1030 card holds in each layout; test restore with the gfx1030 helper active (Flash-Next); assess gfx1030 gather/scatter and what an engine-rank role would need, as a separate decision. 6. A rank without a copy kernel turns the tier off and says which card and why.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Block comparison on every restore in tests; repeated restores per layout, including one with the gfx1030 helper active; no unexplained reply difference.

## Effort & Risk

Tests with the tier on can hang the GPUs.

## Standards



## Acceptance Criteria

Per supported card combination: restored data verified equal, tier disabled with a stated reason where unsupported, hang resolved or shown independent. RDNA2's role in RAM offload is stated from tests, not assumed.

## Notes

2026-11-30 owner approved, to the lead, the proposed first hang round: up to three runs of the setup that hung (experimental lane with rad0076, host tier on, efficient power, long prompts beside a decoding request), about 20 minutes each, stop at the first hang, save logs and check recovery, report and ask again before any other run. To run after the current 2.3 GPU work. Start time and whether someone can restart the host were not stated in the approval.

2026-11-30 owner: RDNA2 can move to the next bump. It is now RSC28; step 5 and the RDNA2 parts of validation and acceptance are not part of this item. This release makes no claim for RAM offload on layouts that include a gfx1030 card. The design must not rule gfx1030 out: copy kernels stay resolved per rank's card, and a rank without one turns the tier off and says why (step 6, which stays).

- 2026-11-30 plan to finish for 2.3 (lead, owner asked to complete the plans): the hang was the R9700 -125 mV undervolt (docs/evidence/2026-11-30-r9700-undervolt-hang), not the tier; the counter lag was the front's 5 s /sessions cache; host-restored tokens are counted per request (#1959). Remaining, bigcherry-2: (1) restore verify option, a native key, default off, comparing restored blocks with the staged bytes, card-free tests; (2) GPU, about 30 min: the failing load (decode beside long prefills) with the tier on at the new efficient, twice, must run clean; (3) GPU: same-build tier on/off on the growing-conversation return (the 2.3 s vs 24.8 s case) with the verify option on, recording restores, failures and reply equality; (4) decide with the owner whether the tier ships on by default for the 27B config, with the host-tier size derived from host memory (no literal). rad0076 then moves from experiment to the production set, or stays experimental with the reason. Done when (1)-(4) are recorded.

the REL02 carry review: #1974 keeps latest steps 2-3 in REL01, carries only step 4 default/derived host-tier capacity to REL02. rad0080 counts host-restored tokens, rad0081 is experimental and its checksum checks host bytes, NOT restored GPU pool bytes; sum is not exact byte equality. Do not claim end-to-end integrity from it. Require matching reply, explicit restored data proof, measured benefit, failure/refusal and cleanup. Two approved efficient failing-load runs, then same-build on/off returning conversation; stop on fault, no further reproduction without owner. Stock host-kv-mib=0 until promotion decision. RDNA2 belongs RSC28, not this gate.

Actual 2.4.1 rebase after #1973: rad0081_tier_verify fails only docs/GUIDE.md tier-verify-GUIDE-1 (expected one anchor, zero). 51/52 catalogue, 38/39 tier-offload, 34/34 stock clean. Narrow documentation anchor reconciliation and rerun full experiment before any tier test. No stock impact.
- 2026-11-30 steps (1)-(3) done (bigcherry-2): (1) rad0081 `kv-tier-verify off|sample|all`, default off (#1973). (2) The failing load with the tier on, verify all, at the new efficient: clean twice (600 s each, 8 long prompts each). (3) Same build, tier on vs off, on the pushed-out 57K-token return: 3.37 s with all 56,704 tokens restored, verify_checked 10,632, verify_failed 0, same reply ids, against 26.76 s recomputed with the tier off (docs/evidence/2026-11-30-rsc26-tier-verify-gpu). Step (4), the default, is the owner's: the tier stays off by default in 2.3 (lead, 2026-11-30).

2026-12-02: mixed-card restore (two gfx1100 ranks plus the gfx1201 rank, TP3) verified once: 6 restores, 436,352 tokens, verify 82,428 checked 0 failed, later replies identical to a tier-off reference at equal cached counts, at stock power and at XTX-only efficient power (docs/evidence/2026-12-02-rsc30-ram-cache-fullsize). The earlier hang class and the reply differences are tied to the R9700 efficient undervolt (-100 mV with the 210 W cap and -300 MHz), not to the host tier (docs/evidence/2026-12-02-rsc30-reply-stability); shipped efficient is now -75 mV by owner decision on limited evidence. RDNA2 (gfx1030) cannot run the engine: archs.yaml gives it the helper role and one format only, so a tier on it is stated unsupported from the config, not tested. Not done: stability soak on mixed cards at the shipped power setting.

2026-12-02 consolidation: the card-combination checks are done or stated (mixed gfx1100 x2 + gfx1201: restore verified; gfx1030: helper role only per archs.yaml, tier unsupported by config; the hang class traces to the R9700 efficient undervolt, tracked in PWR19). The one thing left is the stability soak on the mixed cards, which is RSC30's gate (a): close RSC26 when that soak passes with its record.

2026-12-02 closed by owner decision (home system, no further qualification runs). What is established: mixed-card restore (gfx1100 x2 + gfx1201, TP3 27B) verified equal at stock and at XTX-only efficient power (6 restores, 436,352 tokens, 82,428 verify checks, 0 failures, 18/18 later replies identical at equal cached counts); a scaled soak of 8 segments, 600 returns, 434 restores, 5,186,624 restored tokens, 1,209,471 verify checks, 0 failures, 0 engine errors, 0 hangs (docs/evidence/2026-12-02-rsc30-ram-cache-fullsize). The hang class traces to the R9700 efficient undervolt, not the tier (docs/evidence/2026-12-02-rsc30-reply-stability, tracked in PWR19). gfx1030 cannot run the engine (helper role only per archs.yaml), so the tier is unsupported there by configuration. NOT done and accepted: the validation line asking for repeated restores per layout including one with the gfx1030 helper active was not run; the soak was scaled (58K-token pool), not the 60 GiB size; RSC28 keeps RDNA2 RAM offload.

## Change Log

- 2026-11-29T23:35:27.767892+00:00 (created-by): Created by agent
- 2026-11-29T23:35:41.178335+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-11-29T23:37:36.905950+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:57:53.470452+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:23:55.872765+00:00 (updated-by): Updated: section:title, section:description
- 2026-11-30T10:19:34.419045+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:41:06.864255+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:42:24.732331+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:13:10.775649+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:30:21.959999+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:03:47.576528+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:03:52.853581+00:00 (state-transition): State: pending → completed
