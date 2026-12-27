# Unmerged branches, 27 December 2026

Every branch not contained in main was compared with main, line by line, in the files it changed. Merged pull requests show up here too, because squash merges leave the branch behind. The check finds missing text. It cannot tell whether other code replaced it, so that was judged by reading.

## Brought to main with this record

| Branch | What was only there | Now in |
|---|---|---|
| `node/glm11-iq8r-native` | timings of the first native IQ8R kernel and its load-order variants | [record](../2026-12-23-glm11-iq8r-native/README.md) |
| `node/rsc46-xtx` | unit checks of the first Qwen4 16/8 rows on two XTX | [record](../2026-12-23-rsc46-xtx/README.md) |
| `node/cache-replay` | cache replay harness, tables, unfinished keep-recent method | [record](../2026-12-22-cache-replay/README.md) |
| `node/ranking-fix` | engine reservation: design and its card figures | plan item RUM57 |
| `node/nck26-prefill-plan` | why the prompt GEMM trial stopped, and its shapes | plan item NCK26 |
| `codex-rum64-212/glm11-quant-plan`, `node/glm11-gate-result`, `node/glm11-iq8r17`, `node/glm11-iq8r-promote` | findings on quantisers, junction and narrow IQ8R rows | plan item GLM11 |
| `node/rsc20-ensure-from-test` | scheduler test for a failed cache growth. Correction: rad0073 on main already carries this test (#3454), so nothing is missing | [diff](kv-growth-fault-test.diff) |
| `node/rum56-patch-refs` | report of where patches are named | [diff](patch-refs.diff) |
| `node/nck27-resident-pool` | experts held per rank, for the host pool size | [diff](nck27-resident-experts.diff) |
| `node/rsc56-lane-focus` | step B, one armed helper lane a slot | [diff](rsc56-lane-focus.diff) |
| `node/rsc61-queue-switch` | four-way test switch for the copy queue | [diff](rsc61-queue-switch.diff) |
| `node/rsc62-trace` | route recorder for the helper | [diff](rsc62-route-trace.diff) |

The diffs apply to the source of their day, not to today's main.

## In work, the branch is the only copy

`node/glm15-gated512`, `node/glm15-three-card-lead` (#3886), `node/glm11-iq8r33` (#3881), `node/glm11-iq8r17`, `node/glm11-iq8r-promote`, `codex-rum64-212/glm11-junction`, `node/nck26-single57`, `node/nck26-expert-ship`, `node/nck26-load-order` (#3877), `node/rsc63-build`, `node/rsc63-expert-reader` (#3891), `node/rsc63-table-direct` (#3890), `node/rsc48-score-windows` (#3799), `node/rsc60-clear-on-demand` (#3792), `node/rsc38-front` (#3720).

## Nothing needed

- **Merged by squash; what differs was edited later on main:** the `docs/*` branches, `node/experimental-row-plan`, `node/prequeue-iqr`, `node/ksr09-needs`, `node/glm09-kv-default`, `codex-rum64-212/nck26-pair`, `node/nck26-down`, `node/glm15-low-min`.
- **Merged under another branch, or replaced:** the `node/m212-*`, `node/context-defaults*`, `node/retire-fp8-kv`, `node/rsc24-limits`, `node/rsc38-save-vram`, `node/rsc44-*`, `node/local-layer-ranking`, `node/ranking-local-layers`, `node/live-policy-off`, `node/learned-placement`, `node/floor-physical-admission`, `node/memtest-fixes`, `node/brvp06-explicit-sdk`, `node/nck21-width`, `node/ksr11-experimental-seam`, `node/prequeue-auto-fallback`, `node/rsc45-2121-check`, `node/rsc46-2121-check`, `node/rsc49-report-run2`, `node/rsc52-layouts`, `node/rsc53-experts-first`, `node/rsc61-kv-compute`, `node/glm-rum63-followup`, `fix/exp-rows-closed-plan`, `node/glm15-low-main`, `node/glm15-pieces`, `codex-rum64-212/glm15-three-card`, `codex-rum64-212/glm11-native-quant`, `node/glm11-iq8r48`.
- **Test builds whose results are in their plan items:** `node/rsc57-*` (RSC57), `node/rsc46-arm-u`, `node/rsc46-arm-v`, `codex-nck13/rsc46-fn` (RSC46), `node/reserve-737-scratch` (RUM57).

No branch was deleted.
