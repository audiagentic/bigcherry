---
id: NCK21
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-22T08:27:13.885227+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Check Nano kernel provider parity and recover eight-stream throughput

## Description

Track kernel_selection, provider_parity and mtp as batch size crosses the four-client verification width. Use the 2.12 fixture as the pin baseline. At T0 MTP3 took 19.68 ms for 8.56 tokens per step at four clients and 50.87 ms for 16.39 at eight. No host transfers occurred.

## Steps

1. Trace selected graph rows and internal dispatch on both pins. Check why rad0126 stops at 160 routed rows. Verify buffer bounds and whether the limit is about speed or correctness.
2. Under one XTX lease compare the original, generic and candidate MXFP4 up and down projections around 160, 161, 320 and 640 routed rows. Use 170 for the first legal top-10 launch above 160 and reject malformed 161. Isolate BF16 N40 K3072 GDP m16 versus m64 at the same token widths.
3. Change only the proven bottleneck. Avoid a new fixed limit. Repeat the NCK18 tests at one, four and eight clients under leases. Record changed defaults, selections and library identities before retiring any provider.

## Detailed Solution & Technical Design

The gfx1100 grouped launcher and router already bound small steps at 64 tokens. Use their shared bound for rad0126 up and down dot2 selection. Validate the ten-way route, layout, activation groups, dimensions and chain flag before choosing it. Fall back to the existing kernel for other shapes. Keep BF16 and four full slots. Use the existing scheduler to choose one to three verified drafts per sequence. Measure verification depths from the histogram in /metrics. Interleave incoming prefill with active decoders at auto:1. Leave hybrid lookup enabled.

Smallest disproving test: on one XTX check the two projections at 160 and 170 routes against libref. Reject malformed 161. Isolate GDP at the same boundary. Stop widening if the generic fallback does not cause the measured slowdown, if correctness fails, or if eight clients cannot beat four in aggregate without preserving the primary four-slot control and the approved NCK07 comparison. Revert a failing arm independently. Keep the existing profile if the final binary spills experts or misses retrieval.

## Code Samples & Guidance

```text
small_routes = router.small_tokens * router.top_k
if routes <= small_routes and supported_top_k and projection_checks_pass:
    launch one dot2 grid row per route
else:
    run existing dispatch
for each measured cell:
    counts = verify_histogram_after - verify_histogram_before
    reject negative counts
    report sum(depth * count) / sum(count) when observed
```

## Files



## Validation

Original, wide and generic kernels passed 54 reference checks. The GDP comparison passed six. 16 long and 16 short documents passed the NCK07 paired comparison. The four-slot 250000-token cold probe returned all three facts. Eight-slot throughput rose from 278.54 to 470.85 tok/s greedy and 276.00 to 467.65 sampled. See docs/evidence/2026-12-22-nemochonk/adaptive.md for prompt lengths, disagreements and the sampled solo tradeoff.

## Effort & Risk



## Standards



## Acceptance Criteria

Identify which dispatch causes the time increase or reject the hypothesis with measurements. Require a repeatable end-to-end gain without quality or one/four-client regression for any default change. Keep the four-slot configuration unchanged unless qualified.

## Notes

See docs/evidence/2026-12-22-nemochonk/README.md and RSC39–41.

The 160-route limit sized the first four-client trial. At eight clients it disabled both XTX dot2 projections. Use the same small-token bound as the router and grouped launcher. Keep four slots of 262144 BF16 tokens, adapt one to three drafts and interleave prefill at auto:1. See docs/evidence/2026-12-22-nemochonk/adaptive.md for comparisons, limitations and the eight-slot override. RSC44 tracks the independent host tier.

## Change Log

- 2026-12-22T08:27:13.885227+00:00 (created-by): Created by agent
- 2026-12-22T13:42:56.344648+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:50:37.485013+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-22T14:53:09.882910+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T14:53:26.100613+00:00 (state-transition): State: in_progress → completed
