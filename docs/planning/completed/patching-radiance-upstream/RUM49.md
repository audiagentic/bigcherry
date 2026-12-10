---
id: RUM49
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-10T03:54:15.025267+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
priority: P0
work: S
---

# Engine SIGSEGV in the prefix cache dead sweep after ~10 distinct long prompts (rad0082 replace matched one of two sites)

## Description

The engine process dies with SIGSEGV (si_addr 0x78) after about 10 distinct long prompts (11th 20K-token prompt; 6th 44K-token prompt), on 2070.6.0 and on main, with or without the helper/prequeue. strace -k puts it in PrefixCache::descendant_protected via sweep_root / sweep_dead_budget. rad0082's dead sweep has two identical removal sites; edit kv-cache-prefix-cpp-6 used mode replace with expect_matches=2, which rewrote only the first. The in-reach site erased an entry from map_ without unlink(), leaving its hash in the parent's child list; the next walk dereferenced map_.find(c)->second on end().

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Fix: edit kv-cache-prefix-cpp-6 becomes replace_all. Proof on a lane build of the fix: Qwen4 whole-helper 25/25 distinct 20K-token prompts and 12/12 distinct 44K-token prompts all 200 (old build died on the 11th/6th, 4 of 4 launches); 27B production layout (qwen27b-2xtx, 45 distinct 6-6.5K prompts) 45/45 200 (old build died after request 16). tools/tests/patch 1552 OK plus a pin test. Release 2080.2.1 carries the fix, Gate E PASS (lead).

## Effort & Risk



## Standards



## Acceptance Criteria

Met: repro passes beyond the failing count on Qwen4 (20K and 44K prompts) and on the 27B production layout; both dead-sweep removal sites go through remove_subtree (pin test).

## Notes



## Change Log

- 2026-12-10T03:54:15.025267+00:00 (created-by): Created by bigcherry-2
- 2026-12-10T03:54:25.640247+00:00 (updated-by): Updated: section:description, section:validation, section:acceptance_criteria
- 2026-12-10T05:46:22.379526+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-10T05:46:27.621244+00:00 (state-transition): State: pending → completed
