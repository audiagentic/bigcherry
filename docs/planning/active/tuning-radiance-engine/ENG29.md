---
id: ENG29
order: 36
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:36:29.118568+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Integrated expert execution from Qwen4 to Hy4.1

## Description

Owner request, plan only. Can one Radiance engine use a card for tensor-parallel dense work and also run helper-style whole experts there, with one memory budget and schedule? Start on Qwen4-35B-A3B IQ8R at 32K. Keep production layouts and the dedicated helper path usable throughout. Radiance only. This is the tracking item. Each stage below has its own acceptance tests.

## Steps

1. [ ] [ENG30](ENG30.md) Freeze the Qwen4 production TP3 control and inventory every applicable enhancement.
2. [ ] [ENG31](ENG31.md) Measure the standalone helper control and capture replayable routing traces.
3. [ ] [ENG32](ENG32.md) Bring helper execution into a TP1 engine and prove route, failure and memory parity.
4. [ ] [ENG33](ENG33.md) Share both XTXs between TP2 dense work and integrated expert execution.
5. [ ] [ENG34](ENG34.md) Extend to unequal TP3 and compare attention placement and communication.
6. [ ] [ENG35](ENG35.md) Add the 6900 XT, balance heat and handle misses with no engine-owned routed experts.
7. [ ] [ENG36](ENG36.md) Restore drafting, concurrent serving, prompt overlap, recovery and the rest of the feature matrix.
8. [ ] [ENG37](ENG37.md) Port to Hy4.1, qualify at 1M and decide per layout. Record regressions and rollback.

## Detailed Solution & Technical Design

### Execution contract

Assign roles independently for attention and KV, dense and shared FFN, routed experts, draft, logits and media. One engine owns each physical GPU once. A card may perform several roles. Partition routed experts within every layer so the selected experts on different GPUs can run in parallel. Splitting consecutive layers alone cannot do that. Run a shared expert concurrently only where the graph has independent inputs and buffers. A later layer waits for the previous residual.

Keep three cases distinct in receipts and measurements. Existing whole experts inside a TP rank form the control. The target is an integrated expert executor with its own logical pool and lanes inside the engine. It can share devices with tensor ranks. In the strict arm the conventional TP graph owns zero routed weights, including on a miss. A separate arm may use spare R9700 memory. Report physical residency independently from logical ownership. Never launch two independent allocators on the same card.

### Comparison rules

First prove correctness using identical weights, tokenizer, prompts, cache state, seeds, precision, draft settings and exact transport. Record resolved differences. Compare router choices, scales, per-expert products, weighted sums, residuals and logits on captured inputs. Require exact integer routing and byte-preserving moves. Define floating tolerances from reference repeats before tuning. Explain any routing tie, output difference or tool failure. Include NaN and invalid-route rejection.

Profile each card separately. Split queue wait, copy, kernel, synchronization, combine, spill and idle time. Correlate by request, layer, step and generation. Measure critical path without adding overlapping intervals. Repeat throughput without tracing. Use paired A B B A fresh starts, at least three uncached trials per workload per start, same power and topology. Report per-client decode, aggregate generated tokens divided by group wall time, prompt rate, first token, p50/p95 token gaps, worst stall, VRAM headroom, pinned and available RAM, swap and energy per token where available. Use the existing comparison gate and repeat noisy wins. Require gains beyond observed run variation without material losses in quality, capacity or tail latency. Record trade-offs for owner decision.

Each stage starts from the last passing configuration. Keep a selectable control and isolate changes one at a time. A failed experiment may be removed from the candidate after its failure is recorded. A failed correctness or memory check blocks dependent runs. No silent fallback or automatic production switch.

### Migration checklist

These are starting points for ENG30. Inventory the resolved recipe and active layout again at implementation time. Header names below refer to `engines/radiance/components/moe-remote`. Patch IDs refer to `engines/radiance/patches`. Carry every passing check forward to each larger topology.

| Capability | Current implementation | First check | Required evidence |
|---|---|---|---|
| Whole experts and per-rank kernels | rad0155, rad0016, rad0149 | ENG30 | Per-layer owner counts, actual kernel and device per rank |
| Handoff and route capture | rad0002, rad0043, rad0044 | ENG31 | Replay reproduces the routed rows and reference sums |
| Load, residency and buffers | expert_reader.h, worker_bootstrap.h, worker_footprint.h | ENG32 | Peak and steady allocations reconcile without duplicate weights |
| Admission and generation lifetime | admission_ledger.h, owner_generation.h, lane_reload.h | ENG32 | Cancel, drain and reload leave no stale references |
| Device tables and prequeue | rad0102, native_helper_executor.h, NATIVE_PREQUEUE.md | ENG33 | Launch timestamps, queue depth, eligibility and fallback counts |
| Compaction, lane selection and down projection | route_compact.h, worker_lanes.h, rad0115 | ENG33 | Actual routes and kernels around every width boundary |
| Combine and exchange | worker_combine.h, engine_rank_coordinator.h, libexchange component | ENG34 | Per-link bytes, last rank wait, numerical parity |
| KV owners and checkpointing | kv-cache component and serving session | ENG34 | One budget per owner and identical logical rollback position |
| Heat, misses and movement | heat_publication.h, worker_move_slots.h, worker_policy_live.h | ENG35 | Forced misses, transfer cost, no mixed generations |
| Draft and verification | rad0142, rad0153 | ENG36 | Acceptance by depth, rejection rollback and useful tokens per second |
| Mixed prefill and decode | rad0020, scheduling/bc_prefill_governor.h | ENG36 | Fairness, time to first token and tail gaps at 1, 4 and 8 clients |
| Recovery and diagnostics | moe_helper_watch.h, rad0148, recorder and serving components | ENG36 | Fault identifies rank and stage, restart and fallback succeed |
| Model-specific path | HY01 and the selected Hy4.1 recipe | ENG37 | RAM Engram, full-context retrieval, measured placement and memory limits |

### Moving the layouts to in-engine experts (2 January 2027)

Owner request: bring the other layouts to engine-based expert parallelism at the same or better performance, drop the helpers where possible, and use whole experts where a layout splits tensors today. Design only. No layout changes and no card runs belong to this section.

**Result.** Only Flash-Next has work to do. First run its three helper processes inside the engine with the same card roles (arm A). Expect equal speed: the gain is one process, one memory plan and less code. Then decide from one rerun of an existing test layout whether the XTX pair should also do dense work (arm B). Qwen4 and NemoChonk already run whole experts inside the engine. The 27B and Glimmer have no experts.

#### Where each layout stands

| Production layout | Experts today | Helper processes | Change proposed |
|---|---|---:|---|
| `flashnext-4gpu` | R9700 runs the trunk and some experts, three helpers run the rest | 3 | A, then a decision on B |
| `qwen4-tp3-iq8r` | whole, 86/86/84 in the tensor ranks | 0 | none |
| `nemochonk-tp3-xtx` | whole, 214/214/84, attention on the R9700, dense on the XTX pair | 0 | none |
| `qwen27b-tp3-long-q8` | none. The start log reports a dense model and 0 B of experts | 0 | does not apply |
| `glimmer15-tp3-iq8r-bf16i8` | none, same log line | 0 | does not apply |

A dense feed-forward layer has no routed parts to place on one card. Its tensor split is the only way to share it.

#### Flash-Next, arm A: the same roles in one process

The R9700 stays the only tensor rank. The XTX pair and the 6900 XT become expert runners owned by the engine. Expert owners, lanes (5 and 32 rows), prequeue, combine, heat file and kernels stay as they are.

- **Evidence for.** On Qwen4 two embedded workers gave 103.93 and 103.83 tokens/s against 104.43 and 104.27 for separate processes, with all 14 replies equal ([controls](../../../evidence/2026-12-30-integrated-qwen/README.md)). On Hy4.1 a 6900 XT worked inside a three-rank engine with prequeue ([trial](../../../evidence/2026-12-31-hy41-fourth/README.md)).
- **Not shown yet.** Flash-Next's IQ4R experts in this form, three runners at once, three card families in one process, and drafting at 4 and 8 clients.
- **Cost.** A fault in any runner stops the engine. The lab version already exits on a lost worker. Restart time must not get worse than today.

#### Flash-Next, arm B: dense work and experts on the same cards

| Arm | Tensor ranks | Expert owners | Known or estimated against production |
|---|---|---|---|
| B1 | XTX pair | XTX pair, R9700 and 6900 XT as runners | `flashnext-tp2xtx` is this shape with helper processes and width-split local experts. On 2.12.1 it read 21 to 24 % fewer prompt tokens/s. A decode step took 5 to 10 % longer at one client and 1 to 10 % less at eight ([evidence](../../../evidence/2026-12-25-flashnext-two-xtx/README.md)). |
| B2 | XTX pair and R9700 | all three, 6900 XT as runner | No run. At most about 930,000 tokens with the 6900 XT full, against 941,800 in production ([RSC70](../run-serving-configuration/RSC70.md)). Adds an exchange per layer. |

Estimated cache for B1 with no expert in RAM, from RSC70's memory figures and an assumed 29 GiB of experts on the R9700:

| Experts on the 6900 XT | B1 tokens |
|---:|---:|
| 3.7 GiB, as today | about 0.5 million |
| 8.5 GiB | about 0.9 million |
| 15.0 GiB, full | about 1.3 million |

More experts on the 6900 XT slowed prompts in December. B1 therefore starts behind on prompts and, at today's share of that card, on cache. Moving the helpers into the engine removes neither cost, as both come from the tensor exchange and the fixed weights on each rank.

**Result, 2 January 2027: B1 fails its rule.** Prompts are 34 % slower than production on the current release. S6 is not written and B2 does not start. Figures are under Validation.

**Decision rule for B1.** After A, rerun `flashnext-tp2xtx` against production on the current release. It needs no new code. Stop if prompts are still slower by more than the spread between two production starts. Otherwise write S6. Do not start B2 unless a card-free declaration shows at least production's cache.

Repeat the rerun if a faster stock prompt kernel for the XTX appears. The modified XTX kernels from Hy4.1 are excluded while their faults are unexplained.

#### Qwen4 and NemoChonk

Arm A is what they run. The other arms have results:

| Arm | Qwen4 | NemoChonk |
|---|---|---|
| B, dense and experts on the same cards | in production. Against two cards: about 10 % more tokens/s at eight clients, 33 % more cache, 35 % longer cold 28,520-token prompt ([evidence](../../../evidence/2026-12-30-qwen4-three-cards/README.md)) | in production |
| C, R9700 as runner | 98.7 against 147.1 tokens/s. Rejected | slower. Rejected ([NCK22](../../completed/run-nemochonk-tp3/NCK22.md)) |
| C, 6900 XT as runner beside three ranks | not run in the engine. All experts already fit | slower as a helper process ([NCK23](../run-nemochonk-tp3/NCK23.md)) |

On Hy4.1 the in-engine 6900 XT gave no consistent throughput gain. For these two models it could only free memory for a larger cache. Revisit when a cache beyond 1.4 million (Qwen4) or 2.7 million tokens (NemoChonk) is wanted.

#### Every role is a layout setting (owner, 2 January 2027)

A new arrangement must be tried by editing the layout file, with no code change and no rebuild. Read from the composed 2.14.0 source:

| Role | Setting | Works today | Missing |
|---|---|---|---|
| Whole experts per tensor rank | `expert-split` | Qwen4 and Flash-Next (our rad0101), NemoChonk, DeepSeek, GLM and Ernie | Hy4.1 cuts every quantised expert into slices and never reads the list. Architectures that divide the experts evenly or by width also ignore it. S0. |
| Attention and cache per rank | `tp-ownership`: `kv`, `q`, `kvfirst`, `lk`, `lv` | the 27B, Glimmer, NemoChonk | Refused for Qwen4, Flash-Next and Hy4.1. Qwen4 and Flash-Next choose their attention ranks themselves. A rank with no attention can be stated for NemoChonk only. S0b. |
| Dense and shared layers per rank | `tp-ownership`: `ffn`, `shx` | as above. `shx` and a zero `ffn` share for NemoChonk only | as above |
| Runner cards | `x-bigcherry.helpers` | Flash-Next and Qwen4, as processes | In the engine: S3. Beside whole experts: S6. |
| Number of ranks | `tp` | 2 or 3 on the production models | Hy4.1 accepts 1, 2 or 4. Three ranks exist only in its lab patch. S0b. |

An arm whose keys are all supported needs only a copied layout under `layouts/radiance/test`, then `explain`, then a start. A key that a model cannot honour must stop the start and be named. Ignoring it is a fault.

**S0, the first step: one patch for `expert-split`.** Put the decision in the architectures' shared code, beside the shared MoE block. An explicit list then means whole experts for quantised formats too, with uneven counts. Each architecture calls it in place of its own division, before it probes the first expert and sizes its buffers. Without a list nothing changes, and the declarations must be equal byte for byte.

- Move the slicing architectures first: Qwen4 with Flash-Next (`qwen4exp`) and Hy4.1 (`hyv4flash`). Then those that divide evenly. Those that read the list already keep their result.
- The engine compares the stated list with what each rank declared and refuses a difference. This catches an architecture without the call.
- It replaces rad0101 and the `expert-split` part of the Hy4.1 lab patch. Delete both in the same PR. rad0101's refusal of runners beside whole experts moves into the shared code until S6 lifts it.
- Counts stay even, and each rank needs at least as many experts as a token selects. The kernels require both.
- Tests, no card: for every MoE architecture we can declare, each expert has one owner for even and uneven lists at two and three ranks, where that count is supported. A bad list is refused. No list gives the old declaration. Then one short Qwen4 start to compare with rad0101.

**S0b: `tp-ownership` for Qwen4, Flash-Next and Hy4.1**, including a rank with no attention, and three ranks for Hy4.1. This is work per architecture, because attention, recurrent state and drafter are declared there. Do it for a model only when an arm needs it. For Hy4.1 this is step 5 of [ENG39](ENG39.md), which also needs owners per layer. S0 alone makes no new Hy4.1 three-card arm possible.

**What a setting can never supply:** a kernel for a format, width or card that has none, or memory a card lacks. Both must be refused before weights load. Width matters here: whole experts use the full-width kernel where slices used a narrower one.

#### What the engine needs, in order

Each step is one PR, leaves the helper processes working and carries no model names.

| Step | Change | Stage | Done when |
|---|---|---|---|
| S0 | One shared `expert-split` patch, whole quantised experts in every MoE architecture. Replaces rad0101 | ENG33 | The tests above pass and rad0101 is gone |
| S0b | `tp-ownership` for a model when an arm needs it | ENG34 | The stated shares are declared, unsupported ones refused |
| S1 | Replay check for IQ4R routes: owner, rows, scales and weighted sums from captured synthetic input | ENG31 | The separate helper passes on all three card families |
| S2 | Split the worker into a runner object and a thin process entry. Move its process-wide state (stop word, report flag, settings) into the object | ENG32 | Existing component tests pass for two runners in one test process |
| S3 | Engine owns the runners. One setting selects `process` or `engine` for a layout's helper list, default `process` | ENG32 | S1 passes in both modes |
| S4 | One memory plan for all cards. Runner budgets, lanes and staging are reserved before the cache is sized. Kernel selection per card covers runners | ENG32, ENG35 | Same experts per card and cache size as the process mode. An impossible plan is refused before loading |
| S5 | Stop, drain, reload, cancel, lost runner, power save, heat recording, status and feature report | ENG36 | Each fault names the card. Restart works. Status shows experts per runner |
| S6 | Not to be written: B1 failed its rule on 2 January 2027. Was, only if B1 passes: whole IQ4R experts at two ranks together with runners. The engine refuses this today for anything except IQ8R at two ranks | ENG33 | Every expert has one owner. The sum equals the one-rank result within the reference tolerance |
| S7 | Delete the process path, see below | ENG37 | Owner has switched `flashnext-4gpu` |

**S0 is merged** as an experiment (`rad0155_expert_split`), with its promotion in its own PR. Shared-code support covers Qwen4, Flash-Next and Hy4.1. The other architectures that ignore the list are refused at start.

**S1 and S2, 2 January 2027.** One runner's state is now one object, and each of its threads is bound to it. `r3_native_iqr_worker_test --requests` answers requests of 1, 5 and 128 rows with Flash-Next's production experts (W4NL64, layer 20), one runner a card.

| Check | Result |
|---|---|
| R9700, 7900 XTX and 6900 XT, one at a time | Error against the host reference at most 0.17 %, limit 0.5 % |
| The three cards at once in one process | All nine result hashes equal to the separate runs |
| Int8 fixture on the R9700, one runner then two on the same card | All hashes equal |
| `flashnext-4gpu` with its helper processes | Starts, answers and stops cleanly. Speed not measured |

**Open: trellis experts (IQ4R-V4) are not verified through a runner.** With the Qwen4 file on the R9700, the first request differed by 0.93 % from a host reference written for it, over the 0.5 % limit. In a CPU simulation with random data, leaving out one rounding before the int8 step moved a result by 0.74 %, so that limit cannot judge this format. This does not show that the runner is right. The reference was removed. Settle this before any layout uses trellis experts on a runner.

S3 keeps the existing mailbox format, in ordinary pinned memory. Replacing it with direct calls is a later, separate change that needs a measured gain.

#### Checks for arm A

Control and candidate use one build, one layout file and only the S3 setting differs. Fresh starts in the order control, candidate, candidate, control at stock power. First a single start of each. Stop there if the candidate is clearly slower.

| Measure | Reference, release 2140.0.0 with the repaired planner |
|---|---|
| Decode, ms a step, easy / real text | 1 client 18.66 / 18.04, 4 clients 29.61 / 29.96, 8 clients 46.56 / 40.38 |
| Cold prompt, 24,338 tokens | 6.41 s |
| Cache | 941,800 tokens, no expert in RAM |
| Experts | 25,078 over four cards, same number on each card as the control |
| First token with an image | 0.526 s |

These values place the result. The fresh control decides. Report tokens a step beside ms a step because replies differ between starts.

Also require:

- the S1 replay, one known answer near 500,000 tokens, and the Gate E load set
- first token and worst pause under mixed load, no worse than the control
- host memory, pinned memory and start time, no higher than the control
- one start of `flashnext-4gpu-1m-cache` in engine mode. It must reach 1,048,576 tokens with no more experts in RAM than in process mode

**Pass:** nothing is worse beyond the spread of the two controls. There is no minimum gain. The owner then decides on production. Qwen4 and NemoChonk need only their declarations compared byte for byte, as they start no runners.

#### What is deleted, and when

Nothing goes before the owner switches `flashnext-4gpu` and one release has run with it. Until then `process` is the way back.

| Deleted in S7 | Kept and reused |
|---|---|
| Process entry in `r3_moe_worker.cpp`, settings passing and registration wait | Expert reader, kernel backends, native executor |
| Shared-memory naming and attachment between processes, `worker_bootstrap.h` sealing and the layer-map wait across processes | Lanes, prequeue, compaction, combine, pointer tables |
| Helper launch, watch and log reading in the serving component | Footprint arithmetic, admission ledger, heat |
| The `process` setting itself and the single-process lab in `tools/lab/integrated` | Owner map and its publication order |

Test layouts: 16 use helpers (11 Flash-Next, 5 Qwen4). Keep `flashnext-4gpu-1m-cache`, `flashnext-4gpu-bf16i8` and `flashnext-tp2xtx` and move them to engine mode. Remove the others in S7 after checking that no open plan names them. Live moves stay off. Their code (`worker_epoch.h`, `worker_policy_*`) belongs to [RUM57](../patching-radiance-upstream/RUM57.md) and is not decided here.

**S7 as done (3 January 2027).** Three parts, because an installed release must be able to install the next one:

1. bc-serve only starts helpers inside the engine. Its helper children, their readiness, stop and log handling, their time limits (`helper-ready-s`, `helper-stop-s`, `measuring-helper-s`) and the separate helper memory in the plan are gone. `helper.run` may still say `engine`, so that one layout file works on old and new releases; `process` is refused.
2. After a release with part 1: remove the setting from the layouts and the reader, stop shipping `r3_moe_worker` (the installer of earlier releases refuses a bundle without it), and remove the engine's watch of helper process ids (`moe_helper_watch.h`), which is also the barrier the engine waits at until every helper has registered.
3. `r3_moe_worker` stays in the source as a lab program: replays, captures and kernel timing use it through `bc-serve helper-exec`.

### Migration off the helper processes (2 January 2027, ordered by the owner)

1. **Gaps.** Forced expert moves: helper 0 reports by itself when its schedule is over and the owner reads that from the helper's log or, with the helpers inside the engine, from the engine's log. No signal is needed, so both modes work. On cards: a forced schedule inside the engine, and a helper that fails while it serves.
2. **Release.** Bundle 2140.9.2 holds the finished mode. It is compared with the installed release before it is installed for production.
3. **Switch.** `flashnext-4gpu` gets `x-bigcherry.helper.run: engine` and the matching `min-release` once start, answers, images and speed hold on the installed release. Going back is the same edit in reverse.
4. **S7.** Engine becomes the only mode and `helper.run` goes, with the `r3_moe_worker` program, its settings descriptor, the helper children in bc-serve and the liveness watch for a helper process. The other layouts with helpers need no edit: they have no setting of their own and take the one mode. That is eleven Flash-Next and five Qwen4 test layouts; layouts with two engine ranks and a helper need one card start in engine mode first. Hy4.1 uses no helper process: its layout has no helpers, and its lab patch runs the experts of the fourth card inside the engine.

## Code Samples & Guidance

Names are placeholders. The setting in S3, next to the existing helper list:

```yaml
x-bigcherry:
  helpers:            # unchanged: which cards, which placement
    - {arch: "gfx1100", count: "all", placement: "head"}
    - {arch: "gfx1030", count: 1, placement: "tail"}
  helper: {combine: true, run: engine}   # process (default) | engine
```

All roles in one layout. The values show the form and are not a proposal:

```yaml
models:
  m:
    tp: 3
    tp-ownership: "kv=0,0,1;kvfirst=0,0,0;q=0,0,16;ffn=6144,6144,0"   # attention and cache on rank 2, dense on 0 and 1
    expert-split: "214,214,84"                                       # whole experts per rank
x-bigcherry:
  helpers: [{arch: "gfx1030", count: 1, placement: "tail"}]           # expert-only card
```

S0, the shared decision:

```text
place_experts(list, n_all, world, rank, width, cfg):
    if world == 1 or list is empty: return KEEP       # the architecture's own default, unchanged
    (count, base) = rad_expert_split(n_all, world, rank, step 2, list)   or refuse, naming the list
    refuse if calibrating, or if runners are set and the pair is not supported yet
    cfg.n_expert = count;  cfg.expert_base = cfg.probed_expert = base
    cfg.n_expert_all = n_all;  cfg.n_ff_exp = width;  clear the slice tables
    return WHOLE

after declare:
    if list given: for each rank, refuse unless declared count == list[rank]
```

Start, one plan for every card:

```text
start(layout):
    cards = ranks(layout) + runners(layout)
    refuse if a card appears twice
    for c in cards:
        ledger[c] = room(c) - reserve(c)
        ledger[c] -= fixed_bytes(c.role)        # static weights, arena, lanes, tables, staging
        refuse if ledger[c] < 0
    owners = place_experts(heat, ledger, must_stay_on_rank)
    refuse if an expert has no owner or two
    cache  = size_cache(ledger of ranks after owners)
    for r in runners:
        runner[r] = ExpertRunner(card=r, kernels=select(r.arch), owners=owners[r])
        runner[r].load()                        # all in parallel, as today
    wait until every runner is ready, or stop all and name the card
    publish(owners); accept requests
```

One layer. A rank may own experts, a runner only owns experts:

```text
layer(x):
    ids, w = route(x)                           # once, the same on every rank
    for r in runners with routes:
        post(r, lane_for(rows), rows(x, r), ids, w)
    y = shared_ffn(x) + sum(w * expert(x) for local owners)
    for r in runners with routes:
        y += take(r)                            # runner returns its weighted sum
    if tensor ranks > 1:                        # arm B only
        y = all_reduce(y)
    return y
```

With several ranks each rank sends only the routes assigned to it, so that no runner result is added twice.

Stop and faults:

```text
stop():
    close admission; finish or cancel posted work
    for r in runners: r.stop(); join; free

on runner fault(r):
    mark the engine failed with card and stage
    fail open requests; exit                    # then the same path as an engine fault today
```

## Files

Engines and layouts under engines/radiance and layouts/radiance. Use existing tools/lab/radiance and tools/lab/hy41. Link stage evidence here. RSC56 owns standalone helper throughput, RUM57 owns live moves, RSC72 owns placement reporting, HY01 owns model qualification. Reuse their results where identities match.

## Validation

At every stage apply the comparison rules above. Start with card-free tests. Hardware evidence must name the effective configuration and kernel, placement and scheduling receipts. Store compact reproductions and hashes under docs/evidence. Performance measurements use isolated leases. Never infer runtime activation from a build or a graph alone.

### S3, 2 January 2027

`x-bigcherry.helper.run: engine` runs the helpers on threads of the engine process (`libbc_expert_runners.so`). Without it nothing changes: one process a card. No shipped layout sets it.

`flashnext-4gpu` test copy, stock power, one start in each mode on private builds of the same branch (the final engine start includes the fixes below):

| | Processes | In the engine |
|---|---|---|
| Start to running | 176 s | 147 s |
| 3,019-token prompt and 120 tokens | 1.57 s | 1.57 s |
| Requests, rows and routes per helper | 2216 / 141476 / 575216, 2216 / 141476 / 594086, 689 / 135599 / 116458 | identical |
| Kernels loaded ahead of use, per helper card | 44 of 44 | 44 of 44 |
| Queue reloads on the RX 6900 XT | 12 | 12 |

An earlier engine start was compared with the process start on the sealed plan: same experts per card and same memory plan, apart from host memory readings. The final start was not compared again. One start each is not a speed result; B1 stays open. After each start no mailbox, process or card memory was left behind, and there was no card fault.

Found on the cards and fixed:

- The measuring engine exits without teardown, so its runners left the mailbox behind and the next measuring round refused. bc-serve now removes it once that engine is gone.
- The helper passed its card number where the core takes a high-priority flag. That was 0 in every helper process and 1 to 3 inside the engine, and the core refuses to reload a high-priority queue: the RX 6900 XT queue protection (rad0138) was off.
- rad0137 loaded only the kernels in the core's own file ahead of use. It now also covers the file that calls it.
- The core loads kernel libraries on one thread only. Three runners loading at once crashed the engine in one start. A load-only test on the cards crashed on its first try in `bundle_code_object`, while another thread closed the library being read. Runners are now set up one after another; 60 of 60 loads in order were clean. The weights still load in parallel.

Open for S5: helper log lines go to the engine log, so the feature report and the calibration watch, which read helper logs, see none. Forced expert moves in a quality run need a helper process and are refused. A runner fault ends the engine.

### S4, 2 January 2027

bc-serve already plans every card in both modes, so most of S4 came with S3. Checked without cards:

| Condition | Result |
|---|---|
| Same plan as the process mode | `explain` of `flashnext-4gpu`, the one production layout with helpers, is identical. The S3 card starts sealed the same experts per card and memory plan |
| Impossible plan refused before loading | A helper budget above the card's memory is refused when the layout is resolved |
| A card with less free memory than derived | Was missing. bc-serve now reads each helper's report from the engine's log, records it and plans once more, as it does when a helper process refuses. Session test: 23,534 MiB derived, 600 MiB free, planned with 600 |
| Tuning record per card | Was wrong in one case. The record is chosen by the number of cards of one model the engine sees, so a helper card of a rank's model would have counted as a rank. rad0070 now leaves the engine's own helpers out. No shipped layout has such a pair, and it was not run on cards |

No card start was made for S4.

S5 (2027-01-02, card-free): with the helpers inside the engine, bc-serve reads each helper's lines from the engine log, so the feature report, start rates, held experts per helper and the calibration watch are no longer blind. The mailbox keeps its name until the owner has read which helper failed; the owner names that helper and its card, while serving and during start-up, and then removes the mailbox. Forced expert moves are refused before measuring in engine mode, because their report needs a helper process. Component tests pass, including a session in which the mailbox names a failed helper and a log shared by several helpers. Not tested: the start-up form of the message and the forced-moves refusal have no test of their own. Not run on cards yet: the report of a real engine-mode start, stop and restart, and a real lost runner.

S5 on cards and arm A (2027-01-02, test copy of `flashnext-4gpu`, stock power, one build, main at #4204): two engine-mode starts were clean (start, per-helper report, stop, start again). Then fresh starts in the order process, engine, engine, process. No fault, no process or mailbox left, power settings unchanged.

| Measure (mean of two starts) | Process | Engine | Spread of the two controls |
|---|---|---|---|
| Decode, ms a step, 1 / 4 / 8 clients | 18.29 / 28.63 / 40.72 | 18.31 / 28.80 / 40.69 | 0.0 / 0.8 / 2.1 % |
| Tokens/s, 1 / 4 / 8 clients | 144.5 / 334.6 / 442.0 | 144.3 / 334.4 / 445.4 | 0.0 / 1.0 / 1.8 % |
| First token, 1 / 4 / 8 clients | 85.5 / 166.5 / 238.9 ms | 85.9 / 169.2 / 242.7 ms | 0.6 / 0.1 / 4.2 % |
| Cold prompt, 16.7k tokens | 5.68 s | 5.69 s | |
| Cache | 941,800 tokens | 941,800 tokens | |

Experts per card are the same in both modes (4,086 / 9,722 / 9,722 / 1,548). Device memory differs by less than 1 MiB a card. The first token at four clients is 2.6 ms later in both engine starts, which is more than the control spread. In the release load test one engine start gave 401 tokens/s for eight clients on real text against 423 in the other three starts; its step time was not longer. First token and worst pause under mixed load were equal (2.15 s, 0.59 s).

Still to run for arm A: the known answer near 500,000 tokens, the S1 replay, the first token with an image, and a real lost helper.

Long known answer (2027-01-02, engine mode, `flashnext-4gpu` test copy): a passphrase at half depth of a 511,153-token prompt came back exactly. One case.

B1 (2027-01-02): one start of `flashnext-tp2xtx` with helper processes against the two process-mode production starts of arm A, same build, stock power, same workload. The test copy took production's expert ranking and its four adaptive drafts with traversal verification; it kept its own model file, 524,288 cache tokens and no small hand-off lane.

| Measure | Production layout | `flashnext-tp2xtx` | Change |
|---|---|---|---|
| Cold prompt, 16.7k tokens | 2,937 tokens/s | 1,947 tokens/s | -34 % |
| Tokens/s, 1 / 4 / 8 clients | 144.5 / 334.6 / 442.0 | 137.5 / 190.8 / 319.4 | -5 / -43 / -28 % |
| Decode, ms a step, 1 / 4 / 8 clients | 18.29 / 28.63 / 40.72 | 18.44 / 51.14 / 61.70 | +1 / +79 / +52 % |
| Cache | 941,800 tokens | 524,408 tokens (set by the layout) | |

The two production starts were within 1 % of each other on prompts, so B1 fails its rule: S6 is not written and B2 does not start. One start was enough, as the gap is far outside the spread. The decode figures are less certain than the prompt figure: this layout was not tuned for the four drafts, and without the small lane its four-client step is unusually long. No fault, nothing left behind, power settings unchanged.

Engine mode, last checks for arm A (2027-01-02, same build and test copy, stock power):

- Replay (S1) with W4NL64 experts of layer 20 on the R9700, a 7900 XTX and the 6900 XT together: error against the host reference at most 0.16 %, limit 0.5 %. This runs the worker code in its own test program, not through the engine.
- Engine against process, end to end: eight greedy prompts, 1,976 generated tokens, top-20 probabilities identical (KL 0, no divergence).
- Image input: six of six answers right in both modes, first token 0.156 s in both. The picture is small, so this does not compare with the 0.526 s reference above.

Arm A is complete except for a real lost helper on a card, which has only been tested in a fake session.

Before S7: forced expert moves (lab runs) are refused in engine mode, because their report is asked from a helper process. S7 must give them another way to report, or drop them, before it deletes the process path.

Migration, steps 1 and 2 (2 January 2027, `flashnext-4gpu` test copy, stock power):

- Forced expert moves inside the engine, build of #4215: 12 of 12 committed, none aborted, clean stop.
- Simulated lost helper inside the engine: `helper_fault` was set by hand in the mailbox, as helper 1, during a request. bc-serve named helper 1 with its card and exited with an error within about 3 s; no mailbox, process or card memory was left, and a later start served requests. The engine's queue ends with `HSA_STATUS_ERROR_EXCEPTION` in `mailbox_add_prepare_kernel`. That is the designed trap of its wait on a failed helper, as in the RUM31 tests. A helper that really crashes on a card was not tried.
- Release 2140.9.2 inside the engine against the release installed until then (2140.7.1, processes), one start each: 16.7k-token prompts 2,943 and 2,936 tokens/s; 18.28 / 28.47 / 40.82 and 18.28 / 28.97 / 40.86 ms a step at 1 / 4 / 8 clients; same experts per card and cache; image answers 6 of 6 in both. Some short CPU compiles ran beside the 2140.7.1 arm; its figures match the earlier undisturbed process starts. 2140.9.2 is installed for production.
- Open: in the short eight-client sample of the load test, two of three engine-mode starts were 1 to 2 % lower in tokens/s than the three process starts. One sample a start; repeats are needed before the layout is switched.

Load test repeats on the installed release 2140.9.2 (2 and 3 January 2027, `flashnext-4gpu` test copy, stock power, order process, engine, engine, process, five tests a start): eight clients on short prompts 460.1 and 460.6 tokens/s with processes, 460.2 and 462.0 in the engine; on real text 420.3 and 421.6 against 421.0 and 417.4. Single samples of real text range from 409 to 431 in both modes. The earlier 1 to 2 % was scatter between single samples. No fault, clean stops.

Switch: `flashnext-4gpu` takes `x-bigcherry.helper.run: engine` and `min-release: 2140.9.2`, ordered by the owner. The public speed table for this model is empty until the next release test, because it only shows figures measured with the layout's present settings.

Production start (3 January 2027, installed 2140.9.2, layouts of #4219, power profile `efficient`): answers and 6 of 6 images right, load test without failures, clean stop, power restored, no fault.

Before S7, layouts with two engine ranks (3 January 2027, helpers in the engine, stock power):

- On 2140.9.2 the third measuring engine of `flashnext-tp2xtx` ended without a message, inside the helper's code preload (rad0137). bc-serve refused the start. It was one failure in about 180 engine runs with helpers inside; twelve further starts of the layout were clean, so there is no stack trace.
- Cause, from the code and one other log: the engine keeps the kernel records of libraries it closed, and a helper's library can be mapped at their addresses. The preload then takes those kernels for its own. In one start of `flashnext-4gpu` it tried 987 of them without harm; code that is no longer mapped ends the process. One rank or two makes no difference, and a helper process does not open and close the engine's libraries.
- Fix: a closed library's records are marked and the preload skips them. bc-serve also names the signal that ended a measuring engine.
- With the fix `flashnext-tp2xtx` and `qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers` started and answered with helpers in the engine, and `flashnext-4gpu` started three times. All 37 preloads found exactly their own 44 kernels. No fault, clean stops.

S7 part 1 (3 January 2027, own build, stock power): `flashnext-4gpu` started twice and `flashnext-tp2xtx`, which does not name the setting, once. No helper process, all helpers ready, answers and 6 of 6 images right, no failed request, clean stops, no fault. The first load test after the start gave 391 tokens/s on short prompts and 427 on real text at eight clients, as the first test after a start did before the change (391 to 403 and 414 to 430). Plans stored by releases that still had the setting are not reused: the first start measures again (146 s instead of 58 s).

## Effort & Risk

Large overall. S1 and S2 are medium and need no long card time. S3 to S5 are the main work. S6 may never be needed.

- **No speed gain.** Likely for arm A. Its value is less code and one memory plan. If parity fails, keep the helper processes and record why.
- **Shared failure.** One runner fault ends the engine. S5 covers it. Hardware faults already stopped work on other cards in earlier tests.
- **Stale card addresses.** The engine's copies remember, per thread, where a registered host range is mapped for a card. They forget it only when the engine itself frees memory, not when a caller unregisters through HIP. A range registered again at the same host address can then be written through its old card address, which is a GPU fault. In S3 a model reload registers the mailbox again inside the engine process. The worker does copy to the mailbox by its host address: a small lane's results (`native_helper_executor.h`, `enqueue`). That is safe while each process registers it once. In S3 the engine must allocate the mailbox as its own pinned memory, which has one address for host and cards and clears the record when freed. Found with the worker's own request check, which faulted twice on its second request.
- **Process-wide state.** The lab loads a separate library copy per worker to isolate it. S2 must remove the cause before S3.
- **Three card families in one process.** Shown with a 6900 XT on Hy4.1 only. Check kernel selection for each card without running a model first.
- **Arm B built too early.** The rerun of an existing layout comes before any code for it.

## Standards



## Acceptance Criteria

Close after each stage has a recorded disposition with evidence. Every applicable shipping feature must have passed on its target path before claiming parity. A blocked or failed feature keeps that path experimental. Retain negative results and the fastest safe fallback. Only the owner can promote a layout or retire the standalone path.

## Notes

The layout design of 2 January 2027 puts Flash-Next first for product work. The Qwen4 results from ENG30 to ENG33 remain its evidence. ENG39 continues on its own. Its code is a reference for queue and pre-summing, and its modified kernels are not used here.

## Change Log

- 2026-12-30T21:36:29.118568+00:00 (created-by): Created by agent
- 2026-12-30T21:39:36.232082+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-30T21:43:36.385917+00:00 (state-transition): State: pending → in_progress
- 2027-01-01T22:33:26.189117+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:effort_risk, section:notes
- 2027-01-02T03:40:20.809862+00:00 (updated-by): Updated: section:validation
- 2027-01-02T04:22:07.473800+00:00 (updated-by): Updated: section:validation
- 2027-01-02T05:30:50.993226+00:00 (updated-by): Updated: section:validation
- 2027-01-02T05:59:40.302054+00:00 (updated-by): Updated: section:validation
- 2027-01-02T06:37:19.432067+00:00 (updated-by): Updated: section:validation
- 2027-01-02T07:00:02.375929+00:00 (updated-by): Updated: section:validation
- 2027-01-02T11:55:04.334728+00:00 (updated-by): Updated: section:detailed_solution
- 2027-01-02T12:47:37.107278+00:00 (updated-by): Updated: section:validation
- 2027-01-02T13:09:11.932156+00:00 (updated-by): Updated: section:validation
