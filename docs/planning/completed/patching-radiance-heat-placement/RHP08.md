---
id: RHP08
order: 8
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-10-31T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Runtime tail-heat collector

## Description

Establish the actual route frequency and coverage of the experts the 6900 XT owns, including the MTP layer, from the RHP02 feed. The static profile gave the tail 0.68% of routes; natural text gave 1.7%, random-word prompts 14%.

## Steps

1. Write the protocol, experiment or collector against the code as it is (radiance 1.14.0, remote-MoE protocol v19).
2. Land card-free tests first where the item has any logic; measure only with the gpu lease.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Observed route counts match the engine histograms; the static-profile bias is explained; no second production GPU collector.

## Effort & Risk

Depends on: RHP02. Added by the 2026-10-31 GPT review of this plan.

## Standards



## Acceptance Criteria



## Notes

EVIDENCE 2026-11-10 (HL04 lane trace, flashnext-4gpu, routes per 2048-row layer call, tail = the 14 GiB 6900 XT helper): static placement (policy off) cold 27k prompt 2,874 tail routes (~14% of ~20,500 routes), document prefill 195 (~1%); policy on and warmed: cold 1,258 (~6%), document 388 (~2%). Matches the earlier static-profile 0.68%, natural text 1.7%, random-word 14% figures, and shows the tail's share is workload-dependent by 10x, which is what the live policy exploits. Still open from this item: the MTP-layer coverage from the RHP02 shared feed.

2026-11-13: tail-route parity evidence is gathered inside RHP02 slice C (shadow parity); close this item with that evidence rather than a separate collector run.

2026-11-30 superseded by RHP01, not hardware-qualified. Existing pinned histogram and tail measurements remain valid historical evidence; MTP and exact admitted-domain tail parity, static-profile bias, held-out cold/document/long workloads, unchanged output/performance and no new production collector explicitly transferred to RHP01 acceptance (RV4789). Current rank0 HistogramFileSource remains live and covers remote-admitted passes, not all engine passes. RHP02 observer is deprecated; no revival or deletion of the live source implied. Preserve all experiments and original data. See RV4788.

## Current evidence reconciliation (2026-11-10)

The #807 and HL04 tail route evidence partially answers this item. Do not rebuild a duplicate collector: finish parity against coherent engine histograms under held-out workloads.

## First live measurement, 2026-10-31

`R3_MOE_WORKER_HISTOGRAM_PERIOD_S` (RHP02, this change) rewrites the engine's cumulative route histogram `<path>.rank<r>` every N seconds while the engine runs (rename, private non-blocking stream); the file is `uint32[128][512]`, the same format `R3_MOE_WORKER_HEAT` and the launcher's `--heat` read, so a live snapshot can seed the next start. Run: Flash-Next, `flashnext-2xtx-rdna2-tail` with a 4 GiB tail, a documentation-text context sweep (8K, 32K) and three chat prompts (prose, code, French); 25.2 M routes, layer 48 (MTP) present.

Against the static profile (`perf51/heat.rank0`, raw counts), by the placement it would give (XTX 18,640 experts; the tail the 1,740 coldest; the rest host-resident):

| Set | Static share | Live share |
|---|---|---|
| XTX (2 x 22 GiB) | 99.34% | 95.83% |
| host-resident leftover | 0.66% | 3.48% |
| 6900 XT tail (coldest 1,740) | 0.00% | 0.68% |

So the profile under-predicts the leftover traffic five-fold for this mix, and the tail's coldest experts carry 0.68% of routes against 1.68% for the hottest leftovers. Ranking by the live counts would put 98.3% of routes on the XTXs. The hottest 1,740 leftovers are not a usable tail: their worst layer takes 11% of a layer's routes (about 1,800 per 2048-token chunk against the 6900 XT's ~110), which is the prefill stall the head-share layout showed. MTP layer experts carry 0.12% of live routes and are not in the tail set.

Whether the recovered 2.5% of routes shows as speed is open: the tail runs moved host-to-R9700 traffic from 51 to 32 GiB with no change in speed at short context, so the test belongs to RHP10 (long context, where the engine's expert pool shrinks).

## Re-seeding the helpers, and more XTX budget, 2026-10-31 ()

Flash-Next, `flashnext-2xtx-rdna2-tail` (4 GiB tail), the documentation-text sweep at 37K and 147K used context. The live histogram above, inverted the way the launcher's `--heat` file is (hot-first = max - count), against the static profile:

| Arm | Prefill 37K / 147K tok/s | Decode 37K / 147K tok/s | Promotions | Host-to-GPU |
|---|---|---|---|---|
| static heat, XTX 22,528 MiB | 2973 / 2853 | 121 / 126 | 8057 | 84.4 GiB |
| live heat, XTX 22,528 MiB | 3217 / 2887 | 127 / 116 | 8154 | 82.1 GiB |
| live heat, XTX 23,500 MiB | 3221 / 2925 | 113 / 131 | 7261 | 74.4 GiB |

Re-seeding the helpers' ownership from live heat changes nothing measurable: the engine's own heat engine already promotes to the R9700 pool, and what the two XTX sets hold moves little traffic. Raising the XTX budget to 23,500 MiB (the layout's validated limit is VRAM minus the 1,024 MiB reserve, 23,536) cuts host-to-GPU traffic and promotions by about 10% and starts and runs cleanly; the speed differences are inside the run-to-run spread (decode +-5%, prefill a few percent). One run each, self-fitted heat for the live arms: a lead, not a result. The step that would show it in speed is the long-context test (RHP10), where the R9700 pool shrinks as the KV cache fills.

## Change Log

- 2026-11-10T12:07:10.184829+00:00 (updated-by): Updated: section:notes
- 2026-11-13T03:54:45.893911+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4788
- 2026-11-30T00:43:57.580027+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:48:08.631817+00:00 (state-transition): State: pending → superseded
