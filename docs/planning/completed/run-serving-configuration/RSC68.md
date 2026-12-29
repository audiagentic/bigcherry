---
id: RSC68
order: 13
plan: run-serving-configuration
state: deferred
created-at: '2026-12-29T00:07:30.357580+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P2
work: L
---

# Size serving layouts under active cache pressure

## Description

Owner request, 29 December 2026. Find out whether helpers buy useful capacity for concurrent Qwen4 sessions, whether an XTX pair can serve Flash-Next better, and whether NemoChonk can keep more live cache. Screen all five models without starting a server. Preserve the current layouts. Card checks require separate owner approval and a scheduled window.

## Steps

1. Keep the recorded screen and existing layouts. Separate the two Qwen4 kernel formats. Do not repeat the shorter-session test.
2. Retain the live Qwen4 pressure protocol only if the owner requests it. No card time requested.
3. Leave the Flash-Next prompt gap to RSC56 P5 and close NemoChonk 3M. The dense two-card options free a card with tradeoffs.

## Detailed Solution & Technical Design

**No card run recommended.** Keep current layouts. Only an explicit owner decision to prioritize live concurrency over decode speed would reopen the Qwen4 comparison.

### What the offline check establishes

On 29 December, installed 2130.9.0 read the five production and 29 test YAMLs at `5fcfa465d` plus private variants below. For each, run `bc-serve explain NAME --configs DIR --native-config DIR/NAME.yaml --model-root MODELS --work-root WORK --engine-binary ENGINE --json` with the matching release and layouts heat directory. Check result, engine and helper cards, helper budgets, prequeue and lanes. All passed native preflight. This checks parsing and device selection only. It cannot establish memory admission, compiled kernels, actual cache, resident weights or a working start. The JSON's generic model-length field can differ from the resolved session limit. No measurement or serving process was started.

X = RX 7900 XTX, R = R9700, T = RX 6900 XT. 1M means 1,048,576 tokens. Shared capacity is across requests. All numbers below are historical observations or explicitly marked estimates. Exact capacity of unstarted variants is unknown.

| Production model | Cards and measured shared KV | Expert weights off card | Candidate and smallest useful check |
|---|---|---|---|
| Qwen4 IQ8R | XX, 1,048,688 | 3.83 GiB per XTX at full allocation, loaned back when idle | R helper for active long sessions, see below |
| Flash-Next | R engine, XX and T helpers, 524,300 | 77.34 MiB on host, consistent with 32 shadow slots | XX engine with helpers already measured in RSC56 |
| NemoChonk | XXR, 2,665,024 | zero in the replay | Close the 3M proposal to retain resident experts |
| Glimmer | XXR, 2,428,464 | dense | Free R with `glimmer15-tp2-xtx-iq8r`, previously 1,567,472. This trades capacity for a free card. No speed gain assumed and no run proposed. |
| Qwen27B | XXR, 931,504 | dense | Free R with `qwen27b-2xtx`. Shared limit unknown. The owner rejected the lossy wht6 wire used here. No run proposed. |

Sources and limits:

- [RSC53](../../completed/run-serving-configuration/RSC53.md), 26 December, 2130.1.0, and 28 December ENG23 TP2 IQ8R log. The 2130.9.0 Gate E plan `66ff1a02` has the same 11.50 GiB expert budget per card. The previous full-residency single-card observation used IQ4R.
- [RUM57 combined](../../../evidence/RUM57/README.md), 29 December, build `c905189e7`, mixed ranking. Host weights do not establish a visible wait.
- [NCK25](../../../evidence/2026-12-27-nck25/README.md), 27 December, Radiance 2.13.0, build `98a5fc960`. [Glimmer](../../../evidence/2026-12-27-glimmer-production/README.md), 27 December, production repeat on 2130.5.0. Both cap each request at 1M.
- Qwen27B, ENG22 diagnostic qCostR on 28 December, 931,504 total and per request, consistent with the 2130.9.0 Gate E target in `863ebb28`. [Two-XTX history](../../../evidence/2026-11-25-vtp57-regression-sweep-2020-9-2/README.md) is a speed comparison on 2020.9.2, not a current capacity receipt. No new dense-model starts requested.

### Qwen4 sizing

Private copies keep TP2, exact wire, 128/128, three drafts, eight sessions, I8 cache and RAM cache auto. Change only aggregate `kv-cache-tokens` and the stated helper choices. The model still caps a request at 1M. A larger pool matters only with multiple live sessions.

| Requested | No helper, KV per XTX | No helper, host expert GiB per XTX at full occupancy | R helper |
|---|---:|---:|---|
| 1M | 6.19 GiB measured | 3.83 measured | Conditional only. Seek lower TTFT under live pressure. |
| 2M | 11.86 GiB estimated | 9.49 estimated | Defer until demand above 1M warrants sizing each arm. |
| 3M | 17.52 GiB estimated | 15.16 estimated | Marginal. Only if 2M is insufficient and measured reserve permits it. |

Estimate per XTX from the stored plan. Add 5,800 bytes per extra token to 6,647,971,840 bytes of KV. Subtract KV and 190,791,680 bytes of staging from 19,190,058,744 elastic bytes. Divide down by 3,194,880 bytes per slot. This reproduces 3,865 slots at 1M and projects 1,962 and 58 at 2M and 3M. Subtract 32 shadow slots before comparing with 5,120 units per rank. This freezes geometry and overhead. Check page rounding, host pool growth, activation buffers, minimum slots and reserve at measurement. In particular 3M can refuse. Helper placement changes the memory plan, so all three R cases require actual sizing. No promise of zero host weights.

### What the helper timings rule out

[23 December, Radiance 2.12.0](../../../evidence/2026-12-23-qwen4-helper-layouts/README.md) measured TP2 IQ8R at a 1M window with helper prequeue disabled. The no-helper arm took 10.9–11.3 ms per step solo, R took 20.5 and R plus T took 20.6. Do not repeat those settings.

[24 December, Radiance 2.12.1](../../../evidence/2026-12-24-qwen4-helper-prequeue/README.md) found that on IQ4R an XTX helper improved from 18.7 to 13.7 ms solo with prequeue. At eight clients it rose from 524–555 to 652–655 tok/s and still lost to 868–881 with host RAM. The 169 ms on T was upstream IQ4R. Production IQ8R uses `moe_gemm_i8a8_bc`, which already limits the small grid by routed rows. The earlier IQ8R pair with T added took 8.0 vs 7.8 seconds for 32K. The T-only case remains unmeasured.

On resumption, agree the layouts before starting. Bench IQ8R against the CPU reference and [KSR12 bounded IQ4R](../../../evidence/2026-12-25-ksr12-bounded-grid/README.md) against upstream on T. Check output bytes, time and grid from 1 to 512 rows including 1, 4, 8, 17 and 32, plus 2,048. Then test XX with T alone holding the coldest 7.7 GiB against XX alone at 1 and 8 clients and under the active pressure rule below, confirming IQ8R and prequeue. Separately compare the R engine on IQ4R with T bounded, T upstream and no helper. Require the same solo answers and check kernel savings against the bench, recording publication, wait and other hand-off costs.

On TP2 IQ8R with R after the weight-table claim fix, prequeue cut solo time from 20.05 to 15.5 ms but cut eight-client throughput from 444–445 to 334–342 tok/s. Restoring parity needs about 30–33% higher throughput or 23–25% lower time at fixed acceptance. The old 32-row large-lane wait rose from 468 to 751–756 µs per layer. Even recovering all that difference would save only about 11.3–11.5 ms over 40 layers at unchanged compute. This is the ceiling for removing that delay alone. It cannot establish a win over the engine alone. [RSC56](../../../evidence/2026-12-26-rsc56-step-b/README.md) changed lane scheduling on Flash-Next. Its gain cannot be transferred to Qwen4.

**Eligibility.** The shipped test YAMLs explicitly turn prequeue off. The helper accepts IQ8R with power save, static ownership and the native weight-table path. The former −16 was an unissued unfused projection table beside the fused one. RSC54 fixed its claim. Separately, `serving.cpp` derives a second lane only for native W4 through `helper_experts_are_native_w4`. All three R copies passed explain with `handoff.prequeue: auto` and explicit `small-lanes: [4, 32]`. Check actual 'native prequeue on' for both widths and reject fallback. One sequence verifies at most four rows and eight verify 32.

**Map.** Use the engine-first reservation from measured rank facts and a full usage ranking for the remaining units. Confirm the final reservation, expert split, per-rank counts, owner map digest and per-layer helper routes. A stated KV budget disables automatic experts-first cache sizing. That is distinct from the helper owner reservation. The checked-in rank 0 counts served only to parse the copies. They cover half the IDs. Require a complete compatible TP2 recording across both ranges, check counts against tokens and top-k, count replicated counters once and freeze the ranking before timed trials. If missing, collect during the first approved baseline with disjoint training prompts. Stop if coverage or engine-first placement cannot be verified.

### The helper misses the estimated break-even point

Moving both ranks' 3.83 GiB off host RAM needs about 7.7 GiB of helper storage. [16 December, 2090.26.0](../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) measured the 8 GiB R helper on IQ8R. A cold 27K prompt rose from 4.85 to 5.52 s and the solo step from 13.65 to 14.80 ms (+8%). The 23 December fuller helper added about 1.7–2.1 s at 32K. Adding the smaller penalty scaled by 32/27 to the 8.62 s all-resident result below gives about 9.4 s. The fuller case gives 10.3–10.7 s. Even the optimistic projection saves only about 1.3 s against 10.72 s and misses 8.6 s. These are estimates across releases, with different draft and cache behavior. There is no measured reason to expect the helper to recover that gap and preserve step time. The private XXR engine split 86/86/84 also parsed at all three sizes. On 16 December TP3 already took 14.35 ms and 5.70 s versus 13.65 ms and 4.85 s on XX. No TP3 repeat.

### Active pressure test only if requested

[26 December RSC53](../../completed/run-serving-configuration/RSC53.md), 2130.1.0, A B B A with RAM cache on. Idle conversations gave nearly equal results. With seven live requests of 65,017 tokens, production took 25.81 ms a step and 10.72 s to first token on the eighth cold 32K request. Removing the aggregate cap and setting `max-model-len: 524288` kept all experts on card, 591,472 shared tokens, 25.43 ms and 8.62 s. The owner kept the 1M session. Treat this as measured. Do not rerun the short arm.

- If the owner chooses to proceed, run one matched 1M comparison, XX then XX with R. Use the same seven still-generating sessions and an eighth cold 32K request. Measure steps before and during prefill, TTFT and time to finish. Require **R first-token time at most 80% of the matched no-helper time** while retaining the 1M session. At one and eight clients allow at most 2% slower decode steps. Use the same-day measurements for both gates. Stop on either miss.
- For each approved arm record 1 and 8 client decode ms per step and tok/s, accepted draft counts and uncached 2K and 32K prompt time. Use identical prompts, three repeats, same power and release. Check short and long active contexts separately. For 2M and 3M require a workload above the smaller pool's capacity. Fill with live requests up to the same predeclared fraction of measured shared KV in each matched pair, leaving room for the probe and replies. Record actual active tokens, preemption and queue time. The gauge may reflect the draft window. Idle prefix fills are invalid.
- One separate traced R start, outside timed medians. Correlate layer, lane, width, routes and engine enter stamp. Split publish, local work, uncovered wait, helper GPU work, finish and copies. Report medians and p95 at four and 32 rows. Do not subtract timestamps across devices. Stop on fallback, faults or loss of capacity. If a candidate wins, reverse before proposing a change.

### Flash-Next, then NemoChonk

- **Flash-Next. Refer to [RSC56 P5](../../active/run-serving-configuration/RSC56.md).** [24 December UTC, 2.12.1](../../../evidence/2026-12-25-flashnext-two-xtx/README.md) already compared the XX engine using R and T helpers with the R engine using XX and T helpers. With a 32-row lane on both, eight-client code took 40.4 vs 43.8 ms per step, words 41.2 vs 42.5 ms. Solo words lost at 22.7 vs 21.0 ms. The 32K prompt rate was 2,757–2,821 vs 3,543–3,568 tok/s, about 22% slower. The production control has since improved. Private TP2 copies with production IQ4R, four drafts, I8, exact wire, P2P off and 524,288 requested tokens passed explain alone and with R. The checked-in TP2 tests instead use HCBF16. Two XTX alone cannot keep about 65 GiB of weights in roughly 40 GiB available for experts. Actual spill and KV for these new variants remain unknown. No separate trial here.
- **NemoChonk. Close the 3M option.** The existing 214/214/84 split uses the space left after experts. A private 3M cap parsed. At the previous 21.13 GiB R cache for 2,665,024 tokens, proportional scaling requires about 24.9 GiB, roughly 3.8 GiB extra before overhead. Displacing R experts would violate the owner's experts-first priority. [NCK22 helper check](../../../evidence/2026-12-23-nck22-helper/README.md), provisional 2.12.1 on the earlier split, already lost solo step time (11.85–12.22 vs 11.25 ms). No T retry.

## Code Samples & Guidance



## Files

- `layouts/radiance/production/` and `layouts/radiance/test/` as inputs only.
- `engines/radiance/components/serving/{serving.cpp,session.cpp,rank_demand.cpp}` for admission and reservation.
- `engines/radiance/components/moe-remote/{r3_moe_worker.cpp,NATIVE_PREQUEUE.md}` for prequeue eligibility.
- [ENG25](../tuning-radiance-engine/ENG25.md) for histogram coverage and residency.

## Validation

Preflight repeated on native copies only. Before any start agree on the exact arm, cache fill and abort criteria with the reviewer and get owner approval. Preserve logs, resolved manifests, admission refusals, KV at full allocation, shadow and loan counts, transfers, startup and steady-state measurements. Separate the sizing start from performance claims. For finalists compare repeat spread, paired quality on a common reference and long-context retrieval before any promotion.

## Effort & Risk

A valid YAML can still fail on allocation. Demand, loan policy and power can dominate comparisons. Stop on unexplained faults, output degradation or loss of the required context.

## Standards



## Acceptance Criteria

1. Each candidate has an admission result, a capacity and spill measurement or explicit unknown, and a reason to stop or measure.
2. For approved Qwen4 arms report the live-pressure outcome, 1/8-client and prompt tables and trace attribution. Verify the session limit, actual lane use and owner map.
3. Report the Flash-Next and NemoChonk gates or why they remain blocked. Keep production unchanged unless separately approved.

## Notes

29 December. Owner paused layout work before the first bench. Host harness compiled. No new GPU results. Resume on owner request with kernel validation first.

## Change Log

- 2026-12-29T00:07:30.357580+00:00 (created-by): Created by agent

## Reviews

- RV9892
- 2026-12-29T00:09:38.697737+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- RV9893
- 2026-12-29T01:02:13.545266+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:notes
- 2026-12-29T01:02:14.386008+00:00 (state-transition): State: pending → deferred
- 2026-12-29T01:02:37.676196+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-29T10:24:22.009881+00:00 (updated-by): Updated: order=13
