# RUM22 DeepSeek IQ2 text fit probe — 2026-12-05

Historical first pass: **BLOCKED-ON-XTX-LEASE** (superseded by the leased follow-up below). Installed owner 2041.19.4; model container 278,197,639,056 B. Engine code added/removed: **0/0**. No GPU start, canary, build or model mutation.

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

## Leased follow-up

**NOT WORKING: measured planning refuses host RAM; no running state or canary.** Merged current main while retaining the prior probe commit. Acquired the pair immediately with ttl60m; all four cards were free, no KFD processes. Only two cards were visible to this run. Released after clean owner shutdown; all cards free afterward. Engine code +0/-0. An initial redundant runtime override was rejected by installed-prefix verification (exit2); using installed defaults corrected invocation without changing the bundle.

Original pool81920 MiB/rank: measured owner exit97, stop0, elapsed2.652232s. Admission required212288405504 B, available191129190400 B including reserve; shortfall21159215104 B. No GPU memory plan at this gate.

One config-only remedy was tried: replace pool81920 with66523 MiB/rank, derived as floor((180000000000-40489713664)/(2*1048576)). Pool139508842496 B plus reserve40489713664 B =179998556160 B, within ceiling by1443840 B. This is an authored ceiling calculation, not proof of model fit. This retry produced the full measured plan before the native owner requested151746 MiB/rank and retried admission automatically. Requested pinned pools318234427392 B (host KV0); plus reserve =358724141056 B. Available191299059712 B, shortfall167425081344 B; excess over owner ceiling178724141056 B. No final admitted manifest/pinned measurement exists.

Measured plan (bytes unless marked MiB):

| Quantity | Rank0 | Rank1 |
|---|---:|---:|
| Physical capacity |25753026560|25753026560|
| Free at plan |25534922752|25534922752|
| Required rank demand |25417259008|25417160704|
| Fixed rank demand |4559718400|4418271232|
| Rank ledger usable MiB |24240|24240|
| Rank ledger margin bytes |223232|321536|
| Re-split host pool MiB |47261|47126|

Plan vram fields: claimable25107326976, statics4249563136, elastic20857763840, experts20840763392, KV16777216 per rank, KV ceiling15777792, stage0; expert plane70086819840 per card, max expert unit9125888. Rank ledger includes activation31.74/31.65 MiB, staging0.04 MiB, queues24 MiB, queue scratch240 MiB, drift16 MiB and reserve96 MiB. Re-split pool total98971942912 B is a provisional engine allocation budget, distinct from the owner's subsequently derived pinned demand. Host arenas1597440 B pinned; checkpoints2 slots of11845680 B; host-tier slot12800 B per2 tokens, pool2360 tokens. N-gram placement disk, displayed103.00 GiB; no exact table byte count or SSD minimum emitted. Resident-other receipt674299904 B. These are measured planner receipts, not inference execution proof.

Retry exit97, stop0, elapsed12.874963s. Sampled family RSS peak98006392832 B; VRAM peak25280937984 B per card (sum50561875968 B). These cover planning allocation only, include shared/mapped pages in RSS, and are sampled rather than instantaneous maxima. Time to running and inference peaks remain unavailable.

Remedies, ordered by change scope with feasibility limits:

1. Host pool only: tried once; cannot satisfy the measured318234427392 B pinned request within180000000000 B even before reserve.
2. KV/context reduction: only16777216 B device KV per rank at context2048, host KV0; even eliminating it cannot cover178724141056 B host excess. No exact lower-context host saving is emitted.
3. Engram/expert placement: Engram already disk; moving its displayed103.00 GiB into RAM worsens fit. Native owner-derived pool needs inspection/reconciliation against the engine's98971942912 B re-split overflow before prescribing an exact placement change. No bypass or private loader added.
4. SSD tier: native disk Engram already selected. Exact extra expert-spill bytes and smallest SSD tier are not emitted, so no numerical minimum claimed; owner SSD ceiling remains required.
5. Helpers: prior native refusal is an expert with no device layout size (IQ2 shared helper missing); TP4 refuses gfx1030 engine role. Additional capacities34208743424 B and17163091968 B do not establish allocatable expert budgets. No extra card leased or assumed.

This is a change-scope ranking, not a proven fit ranking: planner output does not support a numerical saving for every alternative. RUM22 S2/S3 remain pending. Existing YAML now retains the single tried ceiling-derived remedy. No push.

Full unabridged admission output, engine plan log, plan.json, rank-demand.json and run results are preserved in the ignored manual-log directory for RUM22-deepseek-fit-b and its work-root run. SHA-256 receipts:

- `original-serve.log`: `5cd72e9140e2baa6ce36ca800f19f162e511ca960e7e2dac308d8762aa2eef70`.

- `original-result.json`: `ee63da83c155219bc8b24e84bdb4d8831e8b567c2c17c164916255c8bdff68ec`.

- `remedy-serve.log`: `e98e57d38b7fbd9cb576b986a92ea8ea911c1b8fc277d215e381462dc4d2f3fb`.

- `remedy-result.json`: `bb3bed2b5990ba648fcfc2ce943ce4b4b399dc9d2200ec0a2509158c35da8d8d`.

- `engine-measuring.log`: `6e30bd52155705fc80c00c4fbfa8c0c95847e4bfb107c938965d861fcb702341`.

- `plan.json`: `31138239d6d49c3750ec725899a624228ec76cf51cd877ee59d3a704cff78c34`.

- `rank-demand.json`: `1854b80a67827292adaa003e1041e0ed36231425c2360db27883b6a120aa08d7`.
