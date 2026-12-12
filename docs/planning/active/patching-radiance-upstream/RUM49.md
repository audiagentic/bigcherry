---
id: RUM49
order: 0
plan: patching-radiance-upstream
state: pending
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

Fix: edit kv-cache-prefix-cpp-6 becomes replace_all (both sites use remove_subtree, which unlinks). Proof on a lane build of the fixed patch: 25 distinct 20K-token /v1/completions prompts (Qwen4 IQ8R whole-helper, 65536 context) all 200; the same repro died on the 11th request on the old build in 4 of 4 launches. tools/tests/patch 1552 OK. Not yet run: 44K-token repro and the 27B production layout on the fixed build.

## Effort & Risk



## Standards



## Acceptance Criteria

The 11-prompt repro passes 25 prompts on the fixed build; the 27B production layout is run with the same repro to see if prod was exposed; a card-free test pins that both dead-sweep removal sites go through remove_subtree.

## Notes

2026-12-13: the code fix and its card-free test are merged (#2621). Left: the 44K-token and 27B-layout repro runs on a build carrying it, which need a card window.



## Change Log

- 2026-12-10T03:54:15.025267+00:00 (created-by): Created by bigcherry-2
- 2026-12-10T03:54:25.640247+00:00 (updated-by): Updated: section:description, section:validation, section:acceptance_criteria
