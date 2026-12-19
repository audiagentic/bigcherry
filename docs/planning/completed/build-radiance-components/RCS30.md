---
id: RCS30
order: 0
plan: build-radiance-components
state: completed
created-at: '2026-11-30T04:23:09.091030+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Remove shelved or redundant optional extension build obligations

## Description

REL02 bounded early reduction screen: ngram-helper already owner-shelved; bc-gfx12 not explicitly named in current YAML. Verify real consumers, not merely grep configs. Archive source and evidence, preserve re-entry.

## Steps

1. Trace engine.toml, build/release outputs, serving contract generator/check, model guard, installed/default plugin discovery and experiments. ngram-helper is still a contract_check.cpp input. 2. If no required consumer, archive ngram-helper and migrate all live references atomically; native ngram-placement ram/disk is preferred, not equivalent spare-GPU execution. 3. For bc-gfx12 check actual loaded and winning rows incl implicit defaults; retain validated FP8 small-M capability unless native parity or explicit retirement. 4. If not cheap or safe before baseline, defer the candidate to first follow-on.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

components/{ngram-helper,bc-gfx12,serving/contract}, engine.toml, model_constant_guard.toml, serving-settings inventory, release fixtures.

## Validation

Build and install inventory, contract generation, component discovery, default and explicit kernels, old rollback. For active bc-gfx12 path compare actual row, independent quality and matched decode step time.

## Effort & Risk



## Standards



## Acceptance Criteria

No broken registered consumers or silent loss; history and restoration documented. Count actual component/build obligations removed. Early release only takes proven no-runtime-risk deletion; larger replacement after baseline.

## Notes

2026-11-30 candidate 20c27fd74 archives ngram-helper; eight source files verified byte-identical against pre-retirement candidate, historical settings/allowance, evidence and re-entry recorded in tools/lab/radiance/archive/ngram-helper/RETIREMENT.md. Seven->six active components, two DSO outputs removed; CI and contract consumer migrated. 169/169 offline tests, zero skips, compiled contract_check passes exact candidate defaults/fingerprint. Retain bc-gfx12; future actual-provider/parity assessment belongs to RCS29. Original historical raw runs/driver not recovered, not deleted; owner preservation gap and canonical build/install inventory remain before closure. No extra dedicated GPU campaign.

Canonical 2.4.1 candidate confirms all six retained components build, retired ngram-helper outputs absent from actual runtime, ABI and component CTests pass. See docs/evidence/2026-11-30-rel02-patch-reduction/CANONICAL-BUILD.md. Installed Gate E/rollback and owner acknowledgment of missing historical raw runs remain closure conditions.

the REL02 carry review: actual candidate archive packed/restored, isolated bc-release upgrade from published 2031.5.0 to local 2041.0.0 and rollback verified, no ngram helper outputs; 108 members. Scope of retirement and rollback now evidenced on e8da9db38. #1970 requires refreshed final inventory. Eight original files preserved; historical missing raw driver/logs remain documented, owner disposition not inferred. bc-gfx12 retained and RCS29 owns future parity. No dedicated GPU run for disabled helper.

2026-12-15 review. Technically done: ngram-helper archived, bc-gfx12 kept, installed upgrade and rollback verified, Gate E has passed on every release since. The only open condition is the owner's word on the historical raw runs that were never recovered; close on that statement.

2026-12-19 owner decision: the historical raw runs and driver that were never recovered are written off. No re-measurement is needed. The archived source and retirement record stay for re-entry. Closed.

## Change Log

- 2026-11-30T04:23:09.091030+00:00 (created-by): Created by agent
- 2026-11-30T07:23:12.302963+00:00 (updated-by): Updated: section:notes
- 2026-11-30T09:32:59.543197+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:39:49.268282+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:46:41.766802+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:01:50.011170+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:01:55.622907+00:00 (state-transition): State: pending → completed
