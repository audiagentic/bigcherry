# RUM22 DeepSeek IQ2 text fit probe — 2026-12-05

Status: **BLOCKED-ON-XTX-LEASE**. Installed owner 2041.19.4; model container 278,197,639,056 B. Engine code added/removed: **0/0**. No GPU start, canary, build or model mutation.

## Reproduction

Use the installed `bc-serve explain NAME --native-config YAML --model-root MODEL_ROOT --json` with each YAML in `experiments/radiance/RUM22-deepseek/`. MODEL_ROOT is the external model store. No work-root is passed, so no named-plan cache is reused. These are diagnostic configurations, not admitted production layouts. Text only: mm-max-patches=0, spec=0, context2048, seq1, batch64, BF16 KV, exact TP with host exchange. Initial malformed multimodal keys were rejected and corrected to the native mm-max-patches field before the results below.

| Layout | Installed explain result |
| --- | --- |
| XTX pair TP2, host experts | `result: pass` (parsed configuration only) |
| XTX pair TP2, R9700 head + 6900 XT tail helpers | `bc-serve: memory.helper_budgets_mib: an expert has no device layout size` |
| All four cards TP4 | `architecture gfx1030 cannot run the engine (archs.yaml roles)` |

TP2 reports pool81,920 MiB **per rank**, host-KV0 MiB, host reserve38,614 MiB, ngram-placement=auto. Pool total171,798,691,840 B; reserve40,489,713,664 B; combined212,288,405,504 B. This exceeds the owner host target180,000,000,000 B by32,288,405,504 B before any other allocations. This is authored-budget arithmetic, not a model-derived minimum shortfall. TP4 authored pool40,960 MiB per rank would have the same aggregate pool, but the engine-role refusal precedes planning.

**The offline explain pass emits no per-card model VRAM plan, actual pinned total, device KV bytes or byte shortfall. Those values and the smallest feasible SSD tier remain unavailable.** A pass here cannot be reported as memory admission or model execution.

Physical VRAM observed: each XTX25,753,026,560 B; R970034,208,743,424 B; 6900 XT17,163,091,968 B; total102,877,888,512 B. These are capacities, not allocation plans. The pair totals51,506,053,120 B.

## Measurement gate and next action

Requested the XTX pair lease with ttl90m. Refused: held for a Qwen4 TP2 text canary. Read-only GPU inspection also found an active Radiance process using18,436,186,112 B. No lease was acquired; no other process was stopped. Start seconds, peaks and temperature0 canary are **unmeasured**. The conflicting lease remains authoritative even if its printed expiry appears old.

After that holder releases the pair, run the installed owner measured start under a pair-only90m lease, retain its admission refusal or full per-rank plan, and stop only this task's session. Adjust the host pool from measured demand before treating a configuration as production admissible. Reducing the configured aggregate pool by at least32,288,405,504 B would close only the displayed pool+reserve arithmetic gap; it does not prove weights fit. Reducing context cannot be assigned a byte saving without the device KV plan. No numeric SSD minimum or smallest remedy can be honestly selected yet.

The helper refusal comes from serving.cpp's helper-budget derivation calling experts::laid_out_bytes. IQ2 helper layout/execution must be implemented in the shared native path after RUM19; explicit helper budgets would merely bypass this diagnostic and do not add IQ2 support. TP4 additionally requires a supported gfx1030 engine role and qualified full model rows. Existing gfx11 IQ2 row correctness remains valid and is not full-model proof. No code change was made to bypass either gate.

Local raw output remains in the task's ignored manual-log directory; the coordination report carries the lease/process observation. Neither raw output nor host-specific identifiers are committed. RUM22 S2/S3 remain pending. No push requested.
