---
id: NCK21
order: 0
plan: run-nemochonk-tp3
state: pending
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



## Code Samples & Guidance



## Files



## Validation

Use identical signed fixtures and compare hashes for equivalent paths, otherwise check errors against libref. Check draft acceptance, final answers, cache and residency on matched work. Compare before and after the pin or provider change.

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
