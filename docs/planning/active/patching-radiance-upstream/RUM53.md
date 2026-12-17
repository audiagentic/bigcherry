---
id: RUM53
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-17T21:09:19.305561+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Master plan: bump Radiance 2.9.0 to v2.10.1 (ABI 51)

## Description

Move the pin from 2.9.0 (acd90986) to v2.10.1: two upstream commits, 538 files, plugin ABI 50 to 51. Triage verdict: patches-affected (64 of 66 managed patches anchored in changed files; two drift failures in the libr3d-bc native rewrite of r4d_moe; upstream removed the MoE block option sh_router_rows). Gains for our rows are unknown: upstream notes name none; the engine-relevant changes are the MoE block (cyclic TP6, gated int8 expert rows, sparse6 W4A8), r4d_moe.hip (+1300 lines), int8 GEMM, hc_bf16 and qsa-pair attention. Most of the diff is other model families and other GPU families. Order: land N4 and delete the private lane first (fewer helper kernels to carry), then bump; RUM52 (cluster merges, anchor-repair suggestions) runs ahead of or alongside.



## Steps

- Phase 0, preconditions: N4 merged or parked with a recorded reason; opt-out patch rad0111 promoted; installed release is the comparison baseline.
- Phase 1, per-patch table (GPT, then verified): for each of the 66 managed patches, the file anchors upstream changed, the upstream change in plain words, and the action: keep as is, re-anchor, merge into a cluster patch, drop (upstream now covers it, archive unchanged), or move to an extension point. Output as one table in the plan folder.
- Phase 2, component coupling: plugin ABI 51 on libgeneric-gfx11, libr2d, libr2d-bc, libr3d, libr3d-bc, libr4d-bc, moe-remote, serving; the two r4d_moe rewrite blocks (chained blocks: update the first, then the second); owned-unit candidates r4d_gemm_iqr and r4d_8a8_host_helpers.
- Phase 3, run pin-bump (detached, nice, slice worktree) through declare, drift, compile gate, lane build and CPU smoke; repair by the table; resume.
- Phase 4, contained proof: unit harness for changed rows (hashes, resources); no serving A/B per patch.
- Phase 5, one engine comparison vs the installed release on Flash-Next and the 27B (decode and prefill reported separately), then Gate E on the new release id.
- Phase 6, keep what upstream gives us: list upstream rows that now beat or replace ours (arm B style via the harness) and own only what still wins; record dropped rows with restore points.
- Phase 7, release, install, evidence row; update RUM52 with the measured cost of this bump (hours, anchors re-fit).



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

## Change Log

- 2026-12-17T21:09:19.305561+00:00 (created-by): Created by bigcherry-1
