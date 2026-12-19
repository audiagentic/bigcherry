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

0. Baseline. Land N4 and delete the private helper lane (its exclusive kernels, selection paths, tests); finish the rad0111 disposition. Record the installed comparison release. N4 ship gate: speed level with main (met: 21.2-21.3 ms/step both) and KLD/top-1 against a reference recorded from main, with main's own helper layout as the noise floor; the helper top-k combine (engine gather mul+add vs private fmaf) is a one-rounding difference, not a defect; no arithmetic compatibility mode.
1. Decide what survives. Resolve v2.10.1; run pin-triage (verified-repair pass, PR 3163) with JSON; reconcile every registered patch and owned-origin (r4d_gemm_iqr, r4d_8a8_host_helpers) against upstream: retain, repair, consolidate, move to an owned extension, or superseded (archive whole and unchanged, record successor and evidence). rad0101 (whole-expert split) is a supersession candidate: upstream now derives whole-expert ownership, compare then archive or repair.
2. Declare and port, in an isolated bump worktree, through the pin-bump orchestrator (it writes the pin, built-against and release-line metadata; no manual identity edits). Apply verified repairs; resolve the 10 manual items in dependency order: r4d_moe.hip.rw block 4 (move gfx11 r3_form to a separate kernel argument, keep upstream cyclic6 mode bits 4-6 untouched, update every launcher/declaration/consumer, remove old packing; no other spare-bit range); rad0032 before rad0033 (dependent); rad0048 and its test assert ABI 50 (reconcile to ABI 51 only after checking the KV contract; no ABI 50 compatibility); rad0051 prefill/decode as one KV kernel package (typed hook, not a 750+ line regex; do not raise the guard limit); rad0081 (reattach verification at the new allocation boundary); rad0017, rad0018 (reattach at the lifecycle/ownership declaration boundary). Review changed owned origins; do not just advance origins.toml.
3. Contract. Consolidate surviving clusters (MoE handoff rad0002/0004, TP and pipelined prefill rad0016-0027, three-rank collective rad0032/0033, route replay rad0044, KV ABI rad0048-0054, tier rad0076-0086) with composed-source equality before and after; fewer attachments, not larger regexes. Fold affected RUM26 (N4 deletion), RUM32 (override-library reconciliation against pristine v2.10.1 native libraries; drop redundant overrides), RUM42 (separate form argument, allocation extent, attention instantiation, r3_ helper names) and RUM23 (KV encoding audit against ABI 51) slices into this work; delete each rewrite or helper whose replacement is qualified.
4. Card-free gates: every recipe source and the catalogue-wide patch-rebase-check (radiance-native, radiance, radiance-diag, radiance-routing-evidence, radiance-vtp44-evidence, --all; recipes are the authority); pin-bump resume through drift, owned-origin check, composition-anchor and syntax, components-build, component-plugin-abi (existing layout check stays), component-tests, lane build, CPU smoke; model-roster preflight (retired encodings, IQ8R scale grouping, rank-local shapes, KV formats, kernel selection) before any card.
5. Final kernel roster by unit harness (no per-patch serving A/B): grouped MoE W4/I8 (form, live-row geometry, resources), native helper block on captured routes, IQ8R/IQR rows, B16 attention, three-rank collectives, owned-vs-native rows on gfx1030/gfx1100/gfx1201 where supported. Drop redundant overrides before the integrated run.
6. One integrated candidate against the installed comparison release: Flash-Next 4-GPU, 27B TP3, Qwen4 whole-expert layout if rad0101 changes, affected packed-KV configs; decode and prefill reported separately; pin-bump --accept PASS and the release record (releases/v2.10.1.json) present on the bump branch before merge.
7. Release: merge, pin-release, install, Gate E, evidence row. Close RUM23, RUM50 (after release-time state-path cleanup), RUM52; record the measured bump cost (hours, manual repairs, patches and rewrite blocks removed) in RUM52. Keep separate: RUM14, RUM22, RUM31 (needs inspection), RUM36, RUM51.
Owners: lead (scope, baseline, card windows, acceptance); bigcherry-2 (MoE argument contract, override libraries, attention, kernel measurements); 27B workers (rad0016-0033 / rad0048-0054 / rad0076-0086 / rad0002,0004,0044,0101 packages, one integration owner per overlapping core file); Codex (integration, tests, composition equality, orchestrator run, independent review). Estimate 16-35 engineering hours, two to three working days elapsed.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

2026-12-19 precondition (owner): the tree is main-only before the bump starts and at most five worktrees are active at any time; see BRC07. N4 and the private enqueue deletion are merged; RUM26 C1 (#3183) is merging, C2 and C4 card runs continue.

2026-12-19 owner-approved additions, to cut the patches carried into the bump.

A. In step 1, check for a live user of each of these diagnostic or optional patches and archive (unchanged, with ARCHIVE.md) those with none: rad0081 tier verify (one of the 10 manual repairs), rad0023 timing trace, rad0042 KV self-test, rad0085 recorder, rad0090 step probe. All are listed in a recipe today. Tests of rad0086 and rad0090 refer to rad0085, so check that dependency before archiving it.

B. In step 3, merge patches that move together while repairing their anchors: rad0032 with rad0033 (three-rank collectives, same file, one manual repair each), and the two manual anchors in rad0051.

Moving our kernels out of upstream library files is a separate item and does not hold the bump.

## Change Log

- 2026-12-17T21:09:19.305561+00:00 (created-by): Created by bigcherry-1
- 2026-12-19T00:24:12.441280+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:15:45.836951+00:00 (updated-by): Updated: section:notes
