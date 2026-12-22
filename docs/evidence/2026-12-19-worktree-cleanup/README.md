# Worktree cleanup, 2026-12-19

Worktrees were reduced to at most five active. Merged and in-main branches were finished with managed quarantine refs. This directory keeps the unique work of the remaining branches so any of it can be resumed.

Each bundle `bundles/<branch with / as __>.tar.xz` holds `commits.patch` (branch commits not on main, `git diff origin/main...tip`), `dirty.patch` (tracked edits uncommitted at removal) and `untracked.tar` (untracked files). Restore with `git apply` on a worktree of main. `bundles/_merged-branch-handoffs-and-artifacts.tar.xz` holds the WORKTREE.md handoffs and ignored artifacts of the finished merged worktrees.

| Branch | Tip | Commits ahead | Dirty files | PR | Note |
|---|---|---|---|---|---|
| dot/llamacpp-pin-bump | 73f36c8da0e5 | 21 | 2 | NOPR | docs: record native llama.cpp server link and GPU smoke |
| node/prefill-scheduler-baseline | df4fd270cec1 | 19 | 1 | NOPR | docs(radiance): record mixed-step latency regime evidence |
| chatgpt/qwen4-dn-row-20261208 | 129ead567c1b | 0 | 4 | NOPR | Qwen4 INT8 multi-GPU programme drafts and offline screens; resume from RUM53/Qwen4 plans |
| node/ci-cache-keep-union | cb2d30d2d86f | 2 | 0 | CLOSED#2566 | Merge remote-tracking branch 'origin/main' into node/ci-cache-keep-union |
| node/decode-weight-load-schedule | 7faba979a39c | 0 | 8 | NOPR | tracked/untracked edits only: docs(evidence): record H13a gfx1030 device negative controls (#2160) |
| node/eng11-rate-gap | 73ccf763d3e6 | 15 | 0 | CLOSED#2510 | Merge remote-tracking branch 'origin/main' into node/eng11-rate-gap |
| node/eng14-capture | 7bbcf28c031b | 5 | 0 | NOPR | test(eng14): complete three-seed DFlash2 tree recall screen |
| agent/gdnout-prefetch-derive | 5b6297b4b6eb | 5 | 0 | NOPR | test(radiance): correct W8A8 sweep target binding |
| node/h13-exact-vector-adapter | 7aabe61e7406 | 0 | 3 | NOPR | H13 conversion/exact-vector adapter step; history already on main (HEAD in main); any untracked files are in the bundle |
| node/hc-rows-to-stock | c7075bebd3c0 | 2 | 0 | CLOSED#3004 | chore(radiance): ledger event for the hc rows swap |
| node/helper-route-weight-dtype | 934ef65ebaaa | 22 | 0 | NOPR | docs: ledger events for the draft-layer and native-count fixes |
| node/host-kv-auto-memfree | f8901fbffcc0 | 0 | 17 | NOPR | tracked/untracked edits only: docs(planning): require shared native Radiance helper execution (#2046) |
| feature/inkling2-mini-planning | e05dd65e0228 | 15 | 0 | NOPR | test: prepare native BF16 expert baseline for mixed Inkling TP3 |
| node/rum26-w4-live-first | a3f70c69be11 | 35 | 1 | NOPR | perf(radiance): W4 row GEMV dispatches routed rows first |
| node/native-helper-iq2 | 6e58a5a2ecf5 | 12 | 0 | NOPR | fix(radiance): let any MoE plugin hand off to helpers and size the host pool per rank |
| node/pin-probe | 9d7e308b180b | 0 | 8 | NOPR | tracked/untracked edits only: docs(evidence): Gate E row for 2041.11.1; RSC33 follow-up on the auto host tier stall (#21 |
| chatgpt/qwen4-independent-slices | f3a877f261fc | 3 | 0 | NOPR | Qwen4 INT8 multi-GPU programme drafts and offline screens; resume from RUM53/Qwen4 plans |
| chatgpt/qwen4-layer-graph-qualification | f3a877f261fc | 3 | 5 | NOPR | Qwen4 INT8 multi-GPU programme drafts and offline screens; resume from RUM53/Qwen4 plans |
| chatgpt/qwen4-multigpu-programme | 509900adc4eb | 3 | 0 | NOPR | Qwen4 INT8 multi-GPU programme drafts and offline screens; resume from RUM53/Qwen4 plans |
| chatgpt/qwen4-native-expert-parallel | e77fd041d26f | 10 | 22 | NOPR | Qwen4 INT8 multi-GPU programme drafts and offline screens; resume from RUM53/Qwen4 plans |
| node/rum19-a1-claim-log | 04c2f6606949 | 2 | 0 | CLOSED#2208 | Merge remote-tracking branch 'origin/main' into node/rum19-a1-claim-log |
| acct7/rum19-f0-f1 | 4328aa81b070 | 0 | 1 | NOPR | tracked/untracked edits only: docs(evidence): RSC30 production enable record, Gate E row for 2041.6.0, close RSC30 (#206 |
| node/rum19-fix-sidecar-budget | dd2b55918744 | 0 | 2 | NOPR | tracked/untracked edits only: release:  bc-platform 2.37.0 (#2205) |
| acct/rum32-config-cutover | b5b339cd7692 | 1 | 0 | NOPR | feat(radiance): cut over helper and gfx1201 plugin order |
| acct7/rum32-d2-1 | f75ae8134a3f | 3 | 0 | CLOSED#2697 | Merge remote-tracking branch 'origin/main' into acct7/rum32-d2-1 |
| acct/rum32-libr3-delete-s1 | d2c2604995ba | 1 | 0 | NOPR | refactor(radiance): libr3 stops providing the bf16 gemm_nt, gemm_nt_bias and dense attenti |
| node/rum32-libr3-delete-s1-nom16 | d2c2604995ba | 1 | 4 | NOPR | refactor(radiance): libr3 stops providing the bf16 gemm_nt, gemm_nt_bias and dense attenti |
| node/rum32-libr3-delete-s1-novit | b426d78c9dd9 | 2 | 0 | NOPR | refactor(radiance): retain libr3 H72 vision attention in the native row handoff (RUM32) |
| node/serving-kv-i6r | 7aabe61e7406 | 0 | 8 | NOPR | tracked/untracked edits only: test(serving): guard managed KV dtype against parser drift (#2171) |
| node/stale-worktree-salvage | fdcda0b16b81 | 0 | 2 | NOPR | tracked/untracked edits only: release:  bc-radiance 2090.33.1 (#3181) |
| node/w4-small-row-migration | b41b2b0352eb | 14 | 0 | NOPR | docs(radiance): record the W4 provider row's signature and dropped-fill costs |
| chore/rcs29-s13-lab | d0fb9f12ccc1 | 32 | 0 | NOPR | RCS29 libr3 migration stack branch (throwaway merge stack); superseded by the merged RCS29 slices; patch kept for reference |
| feat/rhp23-layer-envelope | cf2b57135e79 | 2 | 0 | CLOSED#2537 | Merge remote-tracking branch 'origin/main' into feat/rhp23-layer-envelope |
| feat/rsc30-bounded-writeback | f1b1479c9233 | 16 | 1 | NOPR | chore(radiance): test-only owner method names for the GPU qualification, copy-batch and fr |
| impl/rum17-model-admission | 5118a48a37b7 | 1 | 0 | CLOSED#2045 | fix(radiance): validate complete remote expert admission |
| perf/inject-prepare-fusion | d113489b59ce | 2 | 0 | NOPR | perf(radiance): one prepare dispatch for the add op's slot maps on a decode-sized step |
| refactor/rcs29-s08e-vit-quant | 557a17ecae74 | 5 | 0 | CLOSED#2409 | RCS29 libr3 migration stack branch (throwaway merge stack); superseded by the merged RCS29 slices; patch kept for reference |
| refactor/rcs29-stack-s09-s10-s11 | 595539e60abe | 8 | 0 | NOPR | RCS29 libr3 migration stack branch (throwaway merge stack); superseded by the merged RCS29 slices; patch kept for reference |
| refactor/rcs29-stack-s12-gdn | 71d33907155b | 13 | 0 | NOPR | RCS29 libr3 migration stack branch (throwaway merge stack); superseded by the merged RCS29 slices; patch kept for reference |
| test/rcs29-libr3-test-migration | 9178cb995270 | 4 | 0 | NOPR | RCS29 libr3 migration stack branch (throwaway merge stack); superseded by the merged RCS29 slices; patch kept for reference |
| test/rsc30-fullsize | b334c2d140e4 | 0 | 2 | NOPR | tracked/untracked edits only: chore(radiance): provider-registered recorder, tier and scheduler figures (rad0085, MRC09  |
| docs/rum22-canary | cb798c764b71 | 1 | 2 | MERGED#2690 | DeepSeek canary diagnostic retry with explicit tail budget; unmerged README edit, diagnostic script and logs are in the bundle; resume under RUM22 |

Verdict for each bundle (resume, superseded or drop): [TRIAGE.md](TRIAGE.md).
