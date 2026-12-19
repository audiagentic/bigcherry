# Branch cleanup, 2026-12-19

Local and remote branches with no further use were removed. Branches whose pull request merged with the same tip, or whose tip is contained in main, were removed without a copy. Every other removed branch has its commits not on main preserved here as `bundles/<branch with / as __>.tar.xz` (`commits.patch`, `git diff origin/main...tip`). Apply with `git apply` on a worktree of main.

| Branch | Tip | Commits ahead | PR | Note |
|---|---|---|---|---|
| chatgpt/qwen4-converter | dcf2c4f95c58 | 3 | CLOSED, | fix(radiance): qualify Qwen4 patch ownership and source identity |
| chatgpt/qwen4-native-expert-contract | 043052ff4ccf | 4 | CLOSED, | docs(radiance): record merged F3 adoption and native worker dependencies |
| chatgpt/qwen4-native-i8-helpers | e5c23506d30c | 2 | CLOSED, | perf(radiance): stage optional RDNA2 INT8 lane-local tile reuse |
| chatgpt/qwen4-qualification | 209cb58bd850 | 10 | CLOSED, | docs(radiance): align Qwen4 with existing native migration workstreams |
| chatgpt/radiance-media-serving-slim | 2927156c3d43 | 1 | none | docs(plans): retain draft superseded by concurrent consolidation |
| chatgpt/rcs30-ngram-retire | f25028ae471c | 1 | none | refactor(radiance): archive shelved spare GPU ngram helper |
| chore/rsc30-reuse-pool | 4481548992de | 2 | MERGED, | chore(bench): a host-tier arm's smaller VRAM pool is the tier's cost, recorded b |
| codex/bench-session-record | 4678f644d502 | 2 | none | fix(bench): bind MRC08 records to verified released runtime |
| codex/quality-run-metrics | ae35bdcd3459 | 2 | MERGED, | fix(results): validate extensible metric specs |
| dot/radiance-v241-benchmark-docs | 41b8274d50b3 | 3 | MERGED, | docs: distinguish release evidence and check canonical engine pages |
| feat/bump-sweep | 420e75d0ef94 | 2 | MERGED, | docs(evidence): first bump-sweep, 2080.3.1 to 2090.0.0 |
| feat/rsc30-copy-pacing | 9cc9bd7cb1c7 | 2 | none | feat(radiance): no tier copy the front does not need beside a decode-only step;  |
| feat/rsc30-early-publish | 59cec6814d30 | 12 | none | test(radiance): cost bench of the tier tick on decode steps at the reuse workloa |
| feat/rsc30-early-publish-2 | 24cfe6fa1dd4 | 13 | none | chore: merge main (rad0085 recorder) into the early-publication branch |
| node/bump-250-ar-tier-kv | a6ce3a0a99c4 | 21 | none | build(radiance): suffix the all-reduce selector macros and drop the header from  |
| node/bump-250-tests | 1cc5f4bda318 | 34 | none | test(radiance): move the compose collision fixture to a name libr3 still adds |
| node/bump250-gpu-fixes | bd4bedbaa7a5 | 86 | none | docs(evidence): 2.5.0 parity repeat and the search for the prefill gap; DeepSeek |
| node/gdn-tree-xtx | 900ec32ea73e | 1 | none | feat(libr3d-bc): serve gdn_conv_recurrent_update_had_tree from libr4d's one-laun |
| node/live-prefill-trace | e802b5b34916 | 40 | none | docs(radiance): record matched live phase trace qualification |
| node/native-kv-tools | 1bd1b5d4573a | 37 | none | feat(radiance): share native KV format resolver with tuning tools |
| node/native-libs-override | 9d3d5d2281ba | 2 | MERGED, | docs(planning): name BigCherry kernel libraries after upstream with a -bc postfi |
| node/no-version-fingerprints | ea13bc95ed2a | 66 | none | fix(radiance): re-fit the packed-KV selftest diagnostic to 2.5.0 and drop its AB |
| node/plan-expert-layout | 5cd7c12f2b45 | 2 | MERGED, | docs(planning): RHP26 maximises context as well as speed |
| node/power-acceptance | 80f7435122d3 | 4 | MERGED, | fix(power): fence same-lease owner admission and consolidate captures |
| node/qwen4-collective-contract | 24316f50d92e | 2 | MERGED, | docs: candidate A priced (net below the bar) |
| node/qwen4-review-fixes | ec5b84d89e0b | 34 | none | docs(radiance): drop the heading-less bridge README so the summary is the indexe |
| node/rad0077-fixes | 350683e4b204 | 2 | MERGED, | chore(radiance): rad0077 ledger event |
| node/rsc21-effort-note | b28feee55343 | 2 | MERGED, | docs(rsc21): note the max-effort client run and why it was cut short |
| node/rum26-n2-compare | d34736f8985d | 5 | none | chore(lab): N2 CPU reference is opt-in |
| node/rum26-n4-arms | c8c88818b6c4 | 34 | none | chore(radiance): N4ARM lab arms for the native front's wait |
| node/rum26-n4-capture | d09323453d3b | 27 | none | chore(lab): drop helper-kernels, rocprofv3 cannot trace Radiance's runtime |
| node/rum26-n4-w4-native | 8c3163d68c6c | 18 | MERGED, | perf(moe-remote): the native block's counts are the core's routing table, so its |
| node/rum38-s2-iqr-admission | 148c840ae993 | 1 | none | docs: evidence yaml path placeholder |
| node/serving-config-enhancement | f0d9910325ce | 44 | none | docs(serving): record TP3 interleave and admission screen |
| chatgpt/rel02-240-kickstart | df4431ec8978 | 30 | none | fix(radiance): finish tier verify port and native quality completion guard |
| feat/rhp24-route-observer | 5a0597f27da9 | 5 | none | chore(radiance): route observer as an experiment until the canary promotes it |
| node/fix-model-guard-owner | 279f672e0cce | 1 | CLOSED, | fix(lab): model-constant guard entries owned by RSC23 after RSC15 was deferred |
| node/rum26-n4-lanes | d809d8c0563f | 35 | none | chore(radiance): lab arm, helper small lanes 2,4,8 |
| node/rum26-n4-slim | 608d438ad17e | 37 | none | perf(radiance): rad0111 route report opt-out patch and the helper's N4NOREPORT a |
| node/rum36-docs-wording | f48848695d9d | 1 | CLOSED, | docs: heat orientation and engine-first ownership wording |
| node/rum36-session-two-pass | fe3f575fc111 | 11 | CLOSED, | docs: RUM36 draft-window adaptive vs fixed result |
| node/slice-measured-sizing | 18e2ae8c824a | 4 | MERGED, | docs(radiance): record the single-block link-latency kernels as the Flash-Next d |
| refactor/rcs29-seam-b16 | f3331a8d0fc1 | 4 | MERGED (earlier head) | Folds libr3 attention and all-reduce gfx11 text into the rad0051 and rad0017 owned headers (RCS29); relevant to the RUM53 manual repairs for rad0017 and rad0051 |
