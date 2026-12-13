---
id: RUM35
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-06T10:41:52.729243+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P2
---

# Host KV tier as an upstream mechanism plus a HostTierPolicy hook (replaces the 21-file rad0082 integration)

## Description

The host KV tier (components/kv-cache plus patches rad0076 and rad0078 to rad0086) is a policy boundary that is clean, but the integration is a 21-file patch, mostly engine mechanism (rad0082 is about 1448 net lines). A hook alone removes about 19 net lines; the real simplification is upstreaming the mechanism (exclusive tier, prefix closure) and then offering a HostTierPolicy hook, modelled on the existing checkpoint policy. Source analysis: the cache-tier extension audit (patch inventory, bump exposure across 2.2 to 2.5).

## Steps

- - [ ] Propose the exclusive host tier mechanism and prefix closure upstream (spec text, opt-in)
- - [ ] Add the HostTierPolicy interface and static factory in the core, modelled on CheckpointPolicy
- - [ ] Re-express copy_all and overlap methods as policy implementations in components/kv-cache
- - [ ] Shrink rad0082 to the remaining engine glue; delete patches the mechanism replaces (archive unchanged)
- - [ ] Re-run the traffic recorder and cache A/B workloads on the same fixtures; no regression

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Closed as a design study; the proposal is written.

## Effort & Risk



## Standards



## Acceptance Criteria

- The host-tier mechanism/policy boundary is documented as an upstream proposal.
- Current implementation stays until upstream provides a replacement; a hook-only rewrite is not justified.

## Notes

Do not start before the owner decides upstream-first vs managed patch; analysis says a hook-only change is not worth a patch. Reused-first admission stays (owner 2026-12-01).

Closed 2026-12-13 on the RUM16 reconciliation.

## Change Log

- 2026-12-06T10:41:52.729243+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T10:42:15.098538+00:00 (updated-by): Updated: section:description, section:steps, section:notes
- 2026-12-13T11:29:32.222118+00:00 (state-transition): State: pending → completed
