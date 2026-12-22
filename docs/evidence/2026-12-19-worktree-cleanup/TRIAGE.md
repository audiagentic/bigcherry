# Triage of the preserved bundles (BRC07)

22 December 2026 (AEDT). A verdict for each bundle here and in [the branch cleanup](../2026-12-19-branch-cleanup/README.md).
Nothing is deleted: every bundle and quarantine ref stays. The verdicts come from the index notes and the state of the
owning plan item, not from reading each patch, so read the bundle before relying on one.

- **resume**: an open or deferred item, or a paused line of work, can still use it.
- **superseded**: the work landed another way, or the item it served is closed.
- **drop**: nothing open asks for it.

Totals: 15 resume, 61 superseded, 9 drop.

| Branch | Verdict | Why |
|---|---|---|
| agent/gdnout-prefetch-derive | drop | a small change that was closed or never proposed; nothing open asks for it |
| node/ci-cache-keep-union | drop | a small change that was closed or never proposed; nothing open asks for it |
| node/eng11-rate-gap | drop | the owning item is completed or deprecated without it |
| node/eng14-capture | drop | the owning item is completed or deprecated without it |
| node/hc-rows-to-stock | drop | a small change that was closed or never proposed; nothing open asks for it |
| node/pin-probe | drop | a small change that was closed or never proposed; nothing open asks for it |
| node/rum36-docs-wording | drop | RUM36 asks only for one comparison, which these do not supply |
| node/rum36-session-two-pass | drop | RUM36 asks only for one comparison, which these do not supply |
| node/stale-worktree-salvage | drop | a small change that was closed or never proposed; nothing open asks for it |
| docs/rum22-canary | resume | DeepSeek is deferred (RUM22), to be picked up later |
| dot/llamacpp-pin-bump | resume | llama.cpp work is paused, not dropped (docs/planning/LLAMACPP_PAUSE.md) |
| feature/inkling2-mini-planning | resume | Inkling planning; no open item owns it, so keep until the owner drops the model |
| node/helper-route-weight-dtype | resume | RUM26 is open; compare before writing the W4 work again |
| node/native-helper-iq2 | resume | DeepSeek is deferred (RUM22), to be picked up later |
| node/prefill-scheduler-baseline | resume | a measurement record; RHP26 (deferred) or a later prefill study can use it |
| node/rum26-n2-compare | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-n4-arms | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-n4-capture | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-n4-lanes | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-n4-slim | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-n4-w4-native | resume | RUM26 is open (N4 native front and its lab arms) |
| node/rum26-w4-live-first | resume | RUM26 is open; compare before writing the W4 work again |
| node/w4-small-row-migration | resume | RUM26 is open; compare before writing the W4 work again |
| perf/inject-prepare-fusion | resume | RUM26 is open; compare before writing the W4 work again |
| acct/rum32-config-cutover | superseded | RUM32 is superseded by KSR05 and libr3 is deleted |
| acct/rum32-libr3-delete-s1 | superseded | RUM32 is superseded by KSR05 and libr3 is deleted |
| acct7/rum19-f0-f1 | superseded | the owning item is closed |
| acct7/rum32-d2-1 | superseded | RUM32 is superseded by KSR05 and libr3 is deleted |
| chatgpt/qwen4-converter | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| chatgpt/qwen4-dn-row-20261208 | superseded | the Qwen4 layout shipped as qwen4-tp2-xtx-iq8r; RUM53 and RUM19 are closed |
| chatgpt/qwen4-independent-slices | superseded | the Qwen4 layout shipped as qwen4-tp2-xtx-iq8r; RUM53 and RUM19 are closed |
| chatgpt/qwen4-layer-graph-qualification | superseded | the Qwen4 layout shipped as qwen4-tp2-xtx-iq8r; RUM53 and RUM19 are closed |
| chatgpt/qwen4-multigpu-programme | superseded | the Qwen4 layout shipped as qwen4-tp2-xtx-iq8r; RUM53 and RUM19 are closed |
| chatgpt/qwen4-native-expert-contract | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| chatgpt/qwen4-native-expert-parallel | superseded | the Qwen4 layout shipped as qwen4-tp2-xtx-iq8r; RUM53 and RUM19 are closed |
| chatgpt/qwen4-native-i8-helpers | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| chatgpt/qwen4-qualification | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| chatgpt/radiance-media-serving-slim | superseded | the work or its record reached main another way |
| chatgpt/rcs30-ngram-retire | superseded | the work or its record reached main another way |
| chatgpt/rel02-240-kickstart | superseded | the pin is at 2.11 and moving to 2.12; 2.5.0 bump work is history |
| chore/rcs29-s13-lab | superseded | RCS29 is completed; these were its stacks and lab branches |
| chore/rsc30-reuse-pool | superseded | RSC30 is completed |
| codex/bench-session-record | superseded | the work or its record reached main another way |
| codex/quality-run-metrics | superseded | the work or its record reached main another way |
| dot/radiance-v241-benchmark-docs | superseded | the work or its record reached main another way |
| feat/bump-sweep | superseded | the work or its record reached main another way |
| feat/rhp23-layer-envelope | superseded | the owning item is closed |
| feat/rhp24-route-observer | superseded | the work or its record reached main another way |
| feat/rsc30-bounded-writeback | superseded | RSC30 is completed |
| feat/rsc30-copy-pacing | superseded | RSC30 is completed |
| feat/rsc30-early-publish | superseded | RSC30 is completed |
| feat/rsc30-early-publish-2 | superseded | RSC30 is completed |
| impl/rum17-model-admission | superseded | the owning item is closed |
| node/bump-250-ar-tier-kv | superseded | the pin is at 2.11 and moving to 2.12; 2.5.0 bump work is history |
| node/bump-250-tests | superseded | the pin is at 2.11 and moving to 2.12; 2.5.0 bump work is history |
| node/bump250-gpu-fixes | superseded | the pin is at 2.11 and moving to 2.12; 2.5.0 bump work is history |
| node/decode-weight-load-schedule | superseded | the owning item is closed |
| node/fix-model-guard-owner | superseded | the work or its record reached main another way |
| node/gdn-tree-xtx | superseded | gdn row work moved to KSR05 |
| node/h13-exact-vector-adapter | superseded | the owning item is closed |
| node/host-kv-auto-memfree | superseded | RSC30 is completed |
| node/live-prefill-trace | superseded | the work or its record reached main another way |
| node/native-kv-tools | superseded | the work or its record reached main another way |
| node/native-libs-override | superseded | the work or its record reached main another way |
| node/no-version-fingerprints | superseded | the pin is at 2.11 and moving to 2.12; 2.5.0 bump work is history |
| node/plan-expert-layout | superseded | the work or its record reached main another way |
| node/power-acceptance | superseded | the work or its record reached main another way |
| node/qwen4-collective-contract | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| node/qwen4-review-fixes | superseded | Qwen4 is shipped on native paths; the items these fed are closed |
| node/rad0077-fixes | superseded | the work or its record reached main another way |
| node/rsc21-effort-note | superseded | the work or its record reached main another way |
| node/rum19-a1-claim-log | superseded | the owning item is closed |
| node/rum19-fix-sidecar-budget | superseded | the owning item is closed |
| node/rum32-libr3-delete-s1-nom16 | superseded | RUM32 is superseded by KSR05 and libr3 is deleted |
| node/rum32-libr3-delete-s1-novit | superseded | RUM32 is superseded by KSR05 and libr3 is deleted |
| node/rum38-s2-iqr-admission | superseded | the work or its record reached main another way |
| node/serving-config-enhancement | superseded | the work or its record reached main another way |
| node/serving-kv-i6r | superseded | the owning item is closed |
| node/slice-measured-sizing | superseded | the work or its record reached main another way |
| refactor/rcs29-s08e-vit-quant | superseded | RCS29 is completed; these were its stacks and lab branches |
| refactor/rcs29-seam-b16 | superseded | the work or its record reached main another way |
| refactor/rcs29-stack-s09-s10-s11 | superseded | RCS29 is completed; these were its stacks and lab branches |
| refactor/rcs29-stack-s12-gdn | superseded | RCS29 is completed; these were its stacks and lab branches |
| test/rcs29-libr3-test-migration | superseded | RCS29 is completed; these were its stacks and lab branches |
| test/rsc30-fullsize | superseded | RSC30 is completed |

`_merged-branch-handoffs-and-artifacts` is a collection of hand-off notes and artifacts rather than a branch: keep it.
