---
id: RSC56
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T11:33:50.499528+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P0
work: L
---

# Flash-Next on two XTX with the R9700 and RX 6900 XT as helpers: make it faster than flashnext-4gpu

## Description

Owner, 2026-12-24: "We should be trying dual xtx with the other cards as helpers and optimizing for performance". The layout exists as a test layout: `flashnext-tp2xtx` (XTX pair as engine, R9700 as head helper, RX 6900 XT as tail helper). The layout to beat is `flashnext-4gpu` (R9700 as engine, the other three as helpers). This item takes over step 8 of RSC50.

### Where it stands

No current run compares the two four-card layouts. The figures below come from different runs and builds, so they show where to look and do not decide anything.

| Measure | flashnext-4gpu | XTX pair, R9700 helper only | XTX pair, both helpers |
|---|---|---|---|
| 1 client, ms a step | 19.5 | 20.0 | 21.6 |
| 4 clients, ms a step | 50.5 (184 tok/s) | not measured | 53 to 56 in November |
| 8 clients, ms a step | 64.0 (295 tok/s) | 57.9 and 59.5 (294 and 298 tok/s) | 66 to 68 in November |
| Cold prompt | 99,400 tokens in 28.2 s: 3,520 tok/s | about 1,950 tok/s in November | 30,057 tokens in 18.6 s: 1,620 tok/s (9 December) |
| Shared cache in that run | 1,429,204 tokens | 262,264 | 524,408 (1 client only) |

- **Decode can win.** RAD49 rejected this engine shape in November at 72 to 81 ms a step for six clients. With pre-queued helpers the three-card form now takes 58 to 60 ms at eight, against 64 for flashnext-4gpu, which held a larger cache.
- **Prompt reading is the hard part.** It is about half the speed of flashnext-4gpu. In November's profile of two XTX, routed experts took 44 % of prompt time, the exchange between the cards 22 to 23 % and waiting for the helper about 15 %. Removing all exchange and all waiting would give about 2,600 tok/s. Passing 3,520 also needs the expert work on the XTX pair to fall by more than a third.

### Two findings that set the order

1. **The expert ranking does not fit the traffic we measure with.** The heat file was recorded on flashnext-4gpu with code and documents. By that file the R9700 should get 13 % of the expert work in the three-card run; its log shows 43 %. With both helpers the file says 32 % and 1 %, the logs 52 % and 17 %. The benchmark text is generated words, so part of this may be the benchmark. Until that is settled, neither the placement nor the benchmark can be trusted.
2. **Only one client gets the fast hand-off.** The pre-queued lane takes at most 4 rows: one sequence with three drafts. Four clients send 16 rows and eight send 32, and both take the slow path. For one client on flashnext-4gpu, pre-queueing cut a step from 42 to 19.5 ms.

## Steps

Ordered by expected gain. Each step is its own run or PR and keeps the best setting so far. Gains are estimates until measured; "decode" is ms a step.

| # | Step | Expected gain | Needs | Owner |
|---|---|---|---|---|
| 1 | Baseline: flashnext-4gpu, two XTX with both helpers, two XTX with the R9700 only | Decides what follows | Settings only | bigcherry-4, first |
| 2 | Hand-off at 4 and 8 clients: pre-queue 16 and 32 rows | Largest for decode. Up to half a step was lost to the slow path at one client | A lane setting now, then one new config key and RSC54's delay fix | bigcherry-4 |
| 3 | Expert ranking recorded for this layout, then a split of the work by time | Decode and prompts. The R9700 and the pair should finish together | Recording: none. Split by time: owner planner | bigcherry-4 records, bigcherry-3 confirms the split, bigcherry-2 builds |
| 4 | Wider prompt steps, one expert pass over the whole step | Prompts: part of the 44 % spent in experts | Settings only | bigcherry-4 |
| 5 | Exchange tuning on two cards | Prompts: 3 to 5 % if two cards gain what three did | A tuning run, one `tune-pin` line | bigcherry-4 |
| 6 | Pipelined prompt reading on two cards | Prompts: at most 22 %, about 15 % expected | Patch, only if the bound in step 6 of the design passes | codex-rum64-212, after RUM73 |
| 7 | Drafting: adaptive depth, depth 4, block verification | 0 to 10 % tok/s, by load | Settings; ENG22's rules | bigcherry-4 |
| 8 | RAM cache: prove a conversation returns from RAM | A returning chat in about a second in place of a full re-read | One run | bigcherry-4 |
| 9 | Prompt steps between decode steps (`prefill-interleave`) | Shorter pauses for running replies; no speed gain | Settings | with step 7 |
| 10 | 16/8 cache | Owner's default format; costs some speed at most | Five XTX rows (RSC46, KSR11 step 6) | codex-rum64-212 |
| 11 | Final comparison and the owner's decision | - | Steps kept from above | bigcherry-4, bigcherry-1 |

Stop rule: after step 5, if prompt reading is still below 2,600 tok/s, or the bound for step 6 fails, tell the owner the trade (faster decode, slower prompts) before more code is written for prompts. Steps 2, 7 and 8 go on in any case, since flashnext-4gpu gains from them too.

## Detailed Solution & Technical Design

### 1. Baseline, the run to do first

Three arms, order A B C C B A, one start each, same day, same release, stock power:

- A `flashnext-4gpu`
- B `flashnext-tp2xtx`
- C `flashnext-tp2xtx-r9700`

All at 524,288 shared tokens, `yarn:2`, 8/8 cache, three drafts, and `prefill-interleave: 0` in all three (4gpu states 0; the others would take `auto:0.25`). Each start:

1. 1, 4 and 8 clients, 256 tokens in and out, three repeats: with the usual generated text, and with text from the repository's code and documents.
2. Cold prompts of 32K and 128K tokens, alone.
3. The routing histogram, kept after the stop. Today only the ones of the measuring start remain in the run folder.
4. From each helper log: requests and routes by lane. From the engine: experts moved, experts read from host memory. Free memory of every card.
5. In one more start of B: an op profile of a 32K prompt and of 8 clients, for steps 3, 4 and 6. Profiling slows the run, so it is not used for speed.

What it settles: whether the RX 6900 XT helps this layout at all. It takes the experts the pair has no room for, but every step waits for the slowest card, and its fixed cost a request was about 190 us in November against 105 on an XTX. If C beats B, the 6900 XT stays idle until step 10 needs its memory. The owner is told so.

The two layouts use different model files (experts in the same format, trunk in 8-bit integer for the XTX). Speed can be compared; quality needs step 11.

### 2. Hand-off at 4 and 8 clients

The helper has up to four small lane classes. bc-serve sets one: drafts + 1 = 4 rows. A lane always runs its full row count, so one 32-row lane would slow a single client.

a. *Settings, same day as step 1.* On the better of B and C: `handoff.small-rows: 16` at 4 clients and `32` at 8. This gives the upper limit of the gain. If neither beats today's setting by 5 %, drop b and look at c alone.

b. *Config key* `x-bigcherry.handoff.small-lanes`, a rising list of at most four. Default derived: drafts + 1 times 1, 2, 4 and 8 sessions, up to max-num-seqs, so 4, 8, 16, 32 here. The derivation must use the largest draft depth in use. The planner already counts lane memory from this list. More pre-queued chains may bring back the delay in c, so b ships only with c.

c. *RSC54's open point.* While small lanes are armed, a large-lane call started about 250 us late in the Qwen4 trace. RSC54 owns the fix; with b fewer steps use the large lane at all.

Also check, from the helper log, which kernel serves 5 to 32 rows. flashnext-4gpu took 39 to 40 ms at 4 clients in November and 50.5 now. Prompts and drafting texts differ between those runs, so it may be nothing; run November's prompts once on the current release to find out.

### 3. Which card holds which experts

The engine keeps the hottest experts that fit, the R9700 takes the next ones up to its budget, the 6900 XT the coldest. At 524,288 tokens: about 10,340 on the pair (each expert split over both cards), 11,706 on the R9700, 2,966 on the 6900 XT, none left in host memory. The planner counts bytes and heat. It has no notion of how fast a card is.

a. *Recording.* Record heat on this layout with code, documents and chat text, and keep a held-out part. Report the share of routes each card gets on the held-out part under the old and new ranking. Use the new file if the pair plus R9700 predictions come within 5 points of the logs. Otherwise the ranking is not the cause and step b must not rely on it.

b. *Split by time.* The helper receives a row once, whatever the number of its experts, so giving the R9700 hotter experts adds no link traffic. It does add kernel time there. Choose the split that lets each layer finish soonest:

- From the profile of step 1 fit, for each card, a fixed cost a request, a cost for each expert touched and a cost for each row.
- Simulate prefill (2,048 rows) and decode (4, 16, 32 rows) from the held-out routes.
- Start from today's plan and swap experts between the pair and the R9700, within the same bytes, while the finishing time falls. Weight prefill and decode by the measured share of time.
- Go on only if the simulation gives 5 % on one phase and costs none on the other. RHP17 was given up partly because no such bound existed.

The Qwen4 sweep of 24 December is the warning: a helper given nearly all experts made one client take 19.0 ms in place of 10.4. Flash-Next differs, since its experts do not fit on the pair, but more on the helper is not better by itself.

c. *Live moves* stay off. The policy refuses two engine cards (RHP20). It becomes worth building only if a and b show that a good static split goes stale between workloads.

**Memory order.** Experts come before cache (RSC53). The pair needs its own room for: static weights 4.2 GiB, work memory 1.7, cache 4.5 at 524,288 tokens, experts 12.3. The 6900 XT still has about 6.9 GiB of its budget free, room for about 2,900 more experts.

### 4. Wider prompt steps

`prefill-span` lets a prompt alone in its step carry several checkpoint intervals. On two cards the engine then reads each expert once for the whole step (`prefill-span-pass: step`, its default). No config of ours uses it.

- Setting: `max-num-batched-tokens: 4096`, `checkpoint-interval: 2048`, `prefill-span: 2`. Not wider: a helper lane takes 4,096 rows.
- Control: 4,096 rows with today's interval of 4,096 and no span. If it does as well, take the simpler one.
- Cost: more work memory, about 1.7 GiB a card at the measured rate. While steps are small the engine lends it to the experts. Record experts moved and decode after a long prompt; no decode loss is allowed.
- First check that the helper path accepts a 4,096-row step on two engine cards. A start and one 32K prompt show it.

### 5. Exchange

Two cards exchange through host memory; there is no direct path. A 2,048-row exchange took about 1.7 ms in November, and a prompt step has 97. Run the engine's own tuning for two XTX with four to eight pieces, single issue and both directions at once, the settings that saved NemoChonk 15.6 % on three cards. They tune the separate exchange, `all_reduce`. On two cards most exchanges here run inside the fused write, so first list which op serves each exchange, and tune that one. `tp-wire: exact` stays: no lossy wire.

### 6. Pipelined prompt reading on two cards

**Why it never happens today.** The model code pipelines a step only if the step spans more than one interval, there is more than one engine card, and the blocks do their own exchange at wide steps. On two cards the exchange is fused into the write of the hidden state for every step size, so the third condition never holds.

**One part is already separate.** On layers with a helper, the expert block already does its own exchange, since the helper's rows must be added first. Only the attention half of those layers, and the few layers without helper experts, are fused.

**The change** (one patch, rows in Code Samples):

1. On two cards, with `pipelined-prefill: on` and a span above 1, declare the fused write and the fused gather only up to decode and verify rows, as four cards already do. Decode keeps its path and its speed.
2. The existing pipelined step then runs: two pieces of 2,048 rows, each piece's exchange beside the other piece's compute.
3. The fused forms are asked for in several places (write, gather, the embedding, the block before). All must use the same limit, or an exchange is done twice or not at all. The test in Validation counts them.
4. Helper: a piece is published and merged on its own, so one step sends two requests a layer. The mailbox allows it, since passes already work that way, but this has not run on two cards.
5. `auto` stays off, so no other layout changes.

**It excludes step 4's gain.** A pipelined step runs the experts a piece at a time. The engine turns the whole-step pass off by itself. So step 6 must beat the best of step 4, not today's setting.

**Computed gain.** A 2,048-row step took 1,263 ms in December. At 22.5 % exchange, 284 ms can overlap.

| Share of the exchange hidden | 30K prompt | tok/s |
|---|---|---|
| none (today) | 18.6 s | 1,620 |
| 70 % | 15.7 s | 1,920 |
| all | 14.4 s | 2,090 |

The fused write saves one pass over the hidden state, well under 1 % of the step by size, so giving it up is not the risk. The exchange running beside compute slows both, which is why 70 % is assumed. Glimmer on the same two cards went from 21.8 to 15.6 s, more than this, but its exchange share was larger.

**Bound before any code:** from step 1's profile take exchange time and compute time of a step as they are now. Build it only if 70 % of the exchange is at least 10 % of the best prompt time after steps 3 to 5.

### 7. Drafting

Flash-Next drafts with a serial head, fixed at three. Order, each against fixed three:

1. `draft-depth: adaptive` with `draft-depth-load`. It needs row-by-row or path verification and cannot be combined with block verification.
2. Fixed depth 4. The pre-queued lane must follow to 5 rows, or one client falls back to the slow path.
3. `draft-verify: block` with fixed depth. Its gain shows only at temperature above 0 (Glimmer: 5 to 9 %), greedy speed is unchanged. The engine code accepts it for a serial head with coupled drafting, which it switches on; no run has shown it on this model.

The best of 1 and 3 is kept, by load. Report accepted tokens a step beside ms a step. bigcherry-4's ENG22 run on flashnext-4gpu can answer 1 and 2 for both layouts, except the lane width.

### 8. RAM cache

The tier starts with 12 GiB on both layouts and says it copies finished conversations. No run shows one coming back. Test in Validation. Snapshots limit it as well: 72 slots at one each 4,096 tokens; RSC44 replaces that count.

### 9. Interleave

`0` reads a new prompt without pause and running replies stop meanwhile. `auto:0.25` gives them a quarter of the time. At about 1.2 s a prompt step this layout pauses longer than flashnext-4gpu, so it needs it more. Measure the longest gap in seven running replies while a 32K prompt arrives, and that prompt's first token, at 0, auto:0.25 and auto:1. RUM66 sets the choice.

### 10. 16/8

Missing: five cache rows for the XTX, 12 queries a cache head, page size 4 (prefill, decode, gated decode, two stores). The two store rows are shared with Qwen4's work. Then `flashnext-tp2xtx-bf16i8`. flashnext-4gpu grew from 8.68 to 12.08 GiB of cache for this. In proportion each XTX needs about 1.8 GiB more, so about 1,500 experts move, and the 6900 XT has room for them. flashnext-4gpu at 16/8 has no such room beyond 862,444 tokens. This is the one clear use of the 6900 XT here.

### 11. Decision

Final A B B A of the best form against flashnext-4gpu with every setting that helped it too (steps 2, 3a and 7). Quality: replay one recorded expert route in both, as plain scores cannot rank cache formats on this model. RSC50 decides the place: at least as fast at 1, 4 and 8 clients and for a cold prompt. If it wins on decode only, the owner chooses with the figures.

## Code Samples & Guidance

```text
# step 2b: lanes derived from sessions and drafts
base  = max_draft_depth + 1                       # 4 here
lanes = unique(min(base * n, large_rows) for n in (1, 2, 4, 8) if n <= max_num_seqs)
require len(lanes) <= 4, ascending
stated small-lanes wins; stated small-rows keeps today's single lane; both stated: refuse
lane of a step = smallest lane with rows >= the step's rows, else the large lane

# step 3b: split by time (offline, held-out routes)
time(card, rows, set) = a[card] + b[card] * experts_touched(set, rows) + c[card] * routes(set, rows)
layer(rows) = max(time(XTX, rows, pair) , time(R9700, rows, H0) + handoff(rows), time(6900, rows, H1) + handoff(rows))
cost = w_prefill * sum(layer(2048)) + w_decode * sum(layer(r) for r in 4, 16, 32)
plan = today's owner map
while best swap (e in pair, f in H0, equal bytes) lowers cost: apply
write plan as a ranking the owner planner reads; a second reader of the plan must give the same digest

# step 6: rad_linear.h, two cards only
fused_rows(g):                                    # replaces ar_exact_write_rows at world == 2
    if g.pipelined_prefill == on and g.span > 1:  return min(max_seqs * (1 + max_spec), max_tok)
    return max_tok                                # today, byte for byte the same graph
used by: ar_hc_write, ar_gather_hc_write, takes_ar, gather_taken, ar_taken, ar_fused_ok (embedding, first norm)
qwen4exp_fp8: pipe_on = span_on and world > 1 and fused_rows(g) < max_tok        # existing line, now reachable
MoeQ::issues_ar(T): already true with a helper; without one it follows from ar_taken
start line when asked for and not possible: 'pipelined-prefill: not used, <reason>'
```

## Files

- engines/radiance/configs/flashnext-tp2xtx.yaml, flashnext-tp2xtx-r9700.yaml (after RSC52 step 1: the test layouts folder outside the release)
- engines/radiance/heat: a file recorded on this layout, if step 3a passes
- engines/radiance/components/serving: xbigcherry.cpp, serving.cpp, manifest_writer.cpp (step 2b); owner planner (step 3b)
- engines/radiance/components/moe-remote: RSC54's fix
- engines/radiance/patches: one new patch for step 6 (rad_linear.h, rad_block_hc.h, qwen4exp_fp8.cpp)
- engines/radiance/components/kernels libr3d-bc: five rows (step 10, RSC46)
- docs/evidence/<date>-flashnext-two-xtx

Related: RSC50 (which layout holds the place), RSC46 and KSR11 (16/8), RSC49 (coverage), RSC53 (cache size), RSC54 (hand-off), ENG22 (drafting), RUM66 (interleave), RUM73 (port to 2.13: patch work waits for it), RAD49 and RHP17 (earlier attempts).

## Validation

Smallest test that could disprove each step, before any larger work:

- 1: the run itself. Two starts of one arm must agree within 3 % in ms a step; otherwise repeat before reading a difference.
- 2a: `small-rows` 16 at 4 clients, 32 at 8. The helper log must show those requests in the small lane. Drop 2b below 5 %.
- 2b: CPU tests for the derived list (1, 2, 6 and 8 sessions; depths 3 and 4; stated values). One client no slower than now.
- 3a: predicted against logged route shares on held-out text.
- 3b: the simulation must first reproduce today's measured times within 10 %. Then 5 % predicted, then a card run.
- 4: one start and one 32K prompt; no helper fault, same greedy reply as piece-by-piece within rounding, faster than the control.
- 5: replies identical (the exchange is exact); cold 32K beyond the spread.
- 6: bound first. Without a card: the graph with the setting off is identical to main's; with it on, a count shows exactly one exchange for each block and row range. On cards: deterministic, one request at a time, replies and token scores equal to off; decode unchanged; the start line says it is pipelined. A run without a helper first, then with.
- 7: ENG22's screen; no load slower.
- 8: a 35K conversation, others until its blocks leave the card, then the same again. Tokens counted as returned from RAM, first token at least five times sooner than cold, same greedy reply as without eviction, decode within the spread. Run on both layouts.
- 9: longest gap and first token as described.
- 10: RSC46's tests.

Every card run: link error counters of the 6900 XT before and after, expert moves, free memory of each card. A run whose helper stops or whose counters show an uncorrected error is void.

## Effort & Risk

Steps 1, 2a, 4, 5, 7, 8 and 9 are settings and card time. Steps 2b and 3b are small to medium code, step 6 one patch, step 10 kernel rows.

- **Prompts may stay slower.** That is likely until the split by time works, and it may not be enough. The stop rule brings the choice to the owner early.
- **flashnext-4gpu gains too** from steps 2, 3a, 7 and 8. The gap is measured again at the end.
- **The slowest card sets every step.** The 6900 XT is on the slowest link and its slot has logged corrected link errors (116 to 120 in one evening). Layout C is the fallback.
- **Memory.** Wider steps, more lanes and 16/8 all take room from experts. Each run records it.
- **Release 2.13.** Settings and runs go ahead on the current release. Patches wait for RUM73.

## Standards



## Acceptance Criteria

Pass figures against flashnext-4gpu measured in the same block, with today's figures for scale:

| Load | flashnext-4gpu now | Needed to take the place | Aim |
|---|---|---|---|
| 1 client | 19.5 ms a step, 143 tok/s | no slower than 4gpu beyond the spread | 18.5 ms |
| 4 clients | 50.5 ms, 184 tok/s | at least 5 % less a step | 40 ms |
| 8 clients | 64.0 ms, 295 tok/s | at least 5 % less a step | 52 ms |
| Cold 32K and 128K prompt | about 3,500 tok/s | no slower | 3,500 tok/s; 2,600 is where the stop rule applies |
| Shared cache | 524,288 tokens | the same, no experts read from host memory | the same at 16/8 |

- The aims are targets, not forecasts. The estimates in this item do not reach the prompt figure without step 3b.
- ms a step is the measure; tok/s is reported with accepted tokens a step, since it follows the text.
- Each step has a result in docs/evidence, including those that lost, and every kept setting was seen acting in a log.
- The owner gets one table with both layouts. The place changes only on the owner's order.

## Notes

Sources of the figures, for whoever repeats them:

- flashnext-4gpu 1/4/8 clients: release 2121.3.0, one start with pre-queueing on (two with it off: 42 ms at one client, 55 at four, 71 at eight). bigcherry-4, 2026-12-24.
- Three cards: bigcherry-4's session-limit runs, 2026-12-24, 262,264 tokens, two starts. With six sessions 48.6 and 50.3 ms, but two of the eight clients then wait.
- Both helpers, 1 client: one start of flashnext-tp2xtx in the session-limit runs, 2026-12-24.
- Prompt 18.6 s and 9.07 s (two XTX helpers behind the R9700): docs/evidence/2026-12-09-rcs29-s13-rehearsal.
- November 4 and 8 clients: docs/evidence/2026-11-24-flashnext-config-comparison. Prompt profile: RAD49.
- Predicted route shares: the owner map of each run's manifest against flashnext-mixed.rank0.heat. Logged shares: routes served by a helper over rows times ten experts a row.

## Change Log

- 2026-12-24T11:33:50.499528+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T11:35:16.761598+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
