---
id: NCK23
order: 23
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-23T14:53:32.574047+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: L
---

# NemoChonk decode on three cards: join the mixer and expert exchanges, balance the cards

## Description

**Parked, 30 December 2026.** Every open step waits for step 1. Trigger: a free card window for one NemoChonk profile, or the owner's start signal.

The placement spill is done (#3998). What is left is decode speed, starting with step 1, the measurement of one step by exchange, launches and waiting; it decides whether the joined exchange is built. The next NemoChonk start also shows the `expert split` line.

Since 28 December 2026 this item also holds, at the end of the notes: scoring and selection in long prompts.

Owner request, 2026-12-24: find the best NemoChonk layout; missing capability may be built.

Today's three-card layout gives 188 tok/s with one client and 489 with eight. Every layout with a helper is slower (79 to 124 and 292 to 439).

Short answer, from a replay of measured per-operation times:

- With one client no single part dominates. Exchanges between cards are 13% of the step, uneven waiting about 11%, the drafter about 16%, and these overlap. The rest is many short launches. No restructuring of three cards doubles this.
- With eight clients the XTX expert kernels dominate. They take 15 of 37 ms, and the R9700 waits 10.6 ms for them.
- The best restructuring sends the mixer's result and the experts' result in one message. It removes 28 of 107 exchanges a step and lets uneven work cancel out. Expected: about 5% with one client and with eight, no new kernel, no change of memory.
- Faster XTX expert kernels are worth more at eight clients: 8 to 16%. Both together: 13 to 20%.
- Prompts are a separate and larger gain: NCK24.

The percentages come from a model, not from a run of the changed engine.

## Steps

Pending, **not started**. The owner took it up again on 27 December and says when it starts. The order:

1. [x] **Time today's layout again.** Done 2 January 2027 on 2140.9.2, [evidence](../../../evidence/2027-01-02-nck23-profile/README.md): 188 and 617 tok/s at 1 and 8 clients; at eight clients the XTX expert GEMMs take 9.1 ms of a timed step and the R9700 waits 9.5. Faster XTX expert kernels are still worth building; the joined exchange is bounded at about 5 % by exchange cost alone. Measurements 3 and 4 and step-by-step waiting were not run.
2. [ ] **Replay again** with the new times, before anything is built: what do faster XTX expert kernels and the joined exchange still gain at 1, 4 and 8 clients? bigcherry-3.
3. [ ] **XTX expert kernels.** Steps 6 and 7 below; they come before the joined exchange. bigcherry-4. Rows sharing weights in the decode up projection was tried on 2 January 2027 and is rejected: same bytes, 42 to 49 % slower ([evidence](../../../evidence/2027-01-02-nck23-up-pair/README.md)). Step 7 is done and step 6 is left: on the earlier figures each is worth well under 1 % of a prompt or of a step.
4. [ ] **Joined exchange** for expert blocks, as designed below. One PR, off by default until the paired quality test passes. The implementer is named at the start.
5. [ ] Afterwards, only if step 1 still shows its cost: the three-rank fused exchange (launches above 15 % of the untimed step). The short draft vocabulary is now [NCK29](NCK29.md).

Not part of it: retuning the expert split or the GDP heads (owner, 26 December: features, not layouts).

### What has changed since the timings below

- **Expert kernels, decode, XTX** (NCK26). The up projection shares an input group over eight outputs (#3645): eight clients went from 544 to 599 tok/s at temperature zero and from 533 to 599 at one. The paired down projection (#3879) takes another 6 % off a step: 22.3 to 21.0 ms at eight clients with draft depth three. Since 3 January 2027 it runs from 16 rows (step 7).
- So part of the "faster XTX expert kernels" gain in the table is already in the product. What is left there is smaller, and so is the R9700's wait. The joined exchange cancels uneven work, so its 5.5 % at eight clients may be smaller too. Step 2 answers this.
- **Exchange.** The three-card exchange now sends in four pieces. The segment probes in NCK26 step 8 show that transfers beside computing cost time and waiting does not. Use today's exchange line in the replay.
- **Assigning experts by use** (NCK26 step 7): no gain proven on new prompts.
- **Still rejected:** any expert helper beside the three cards, and the model on the two XTX cards alone. NCK22 measured the helpers beside three cards, and the two XTX cards with the R9700 as helper: all slower for decode. Two XTX cards with an idle R9700 were ruled out before measuring. Production stays on three cards.

### Expert split against cache, 27 December

Measured by bigcherry-1 on 2130.4.0: stock power, three cards, every expert on its card, one run each, no failed requests.

| Experts a layer, XTX / XTX / R9700 | Cache, tokens | 1 client, tok/s | 8 clients, tok/s | Step, 1 / 8 clients |
|---|---:|---:|---:|---:|
| 164 / 164 / 184 (shipped then) | 1,241,088 | 192.9 | 654.7 | 11.22 / 21.51 ms |
| 188 / 188 / 136 | 1,687,552 | 195.1 | 613.9 | 11.11 / 23.89 ms |
| 214 / 214 / 84 | 2,170,880 | 181.9 | 595.3 | 11.14 / 24.97 ms |

- Experts moved to the XTX cards make room for the cache on the R9700, 36 and 75 % more tokens. At eight clients that costs 6 and 9 % of the speed, since the XTX cards already set the pace there.
- The owner chose 214/214/84 with the 16/8 cache for production on 27 December and accepts the lower speed for the larger cache ([NCK25](../../completed/run-nemochonk-tp3/NCK25.md)). Step 1 times that layout.
- With one client the first two are level within one run.
- This is what faster XTX expert kernels would buy besides speed: a larger cache at less cost.
- These are single runs with the BF16 cache and give no shares of the parts. Step 1 needs its own start on the new layout.
- The engine's first measuring pass gives the cache beside all experts correctly for each split: 1,241,756, 1,688,943 and 2,173,420 tokens. NCK27 part A has to arrive at the same three numbers.

**From [NCK26](../../completed/run-nemochonk-tp3/NCK26.md), 27 December.** Its page keeps the figures. Each is measured on its own, and any repeatable gain ships.

6. [ ] Prompt kernels on the XTX: the expert down projection, then the GDP scan. Down projection, 3 January 2027:
   skipping the empty half of a tile is 15 to 19 % slower at 256 to 512 rows and 4 % faster at 2048, so it is gated
   at 1792 token rows ([evidence](../../../evidence/2027-01-03-nck23-prompt-half-tiles/README.md)). Served, a cold
   31K prompt takes 8.10 s against 8.20 s (A B B A). Left: the GDP scan.
7. [x] Decode groups with 16 to 23 rows. Done 3 January 2027: the existing paired down projection now starts at 16
   token rows on a NemoChonk XTX rank, with 17 to 23 % less kernel time at 16 to 23 rows and the same bytes
   ([evidence](../../../evidence/2027-01-03-nck23-pair-from-16/README.md)). A separate kernel for these sizes was
   also built and was no faster, so it was not added. Served speed not measured.
8. [ ] Experts assigned to the cards by use, at load (#3877, commit `cfce5c236`). One test is left: familiar prompts at eight clients. No repeatable gain there ends it.
9. [ ] Two pieces of a prompt at once. Project again with today's kernels first; the design comes to bigcherry-3.
10. [ ] Three-rank gather that writes a card's own part while sending it. First find out without a card which gather kernel the prompt uses.

## Detailed Solution & Technical Design

### What bounds decode now

State of 24 December, before the new expert kernels.

Source: per-operation timing on all three cards, shipped layout with a 262,144-token test cache, greedy, drafting on. Per-operation timing slows the step (19.2 ms against 11.2 ms with one client, 35.4 against 22.4 with eight), so use the shares, not the milliseconds. The table counts operation time only.

| Part, ms a step | 1 client: XTX / R9700 | 8 clients: XTX / R9700 |
|---|---:|---:|
| Expert kernels | 2.4 / 2.3 | 14.9 / 9.2 |
| Router, latent projection, scatter, gather | 1.6 / 1.2 | 2.2 / 1.4 |
| Mixers (GDP; attention on the R9700 only) | 2.5 / 2.8 | 3.3 / 3.3 |
| Shared expert | 1.2 / 0.9 | 1.7 / 1.0 |
| Residual reads and writes, norms | 3.0 / 2.7 | 3.5 / 2.8 |
| Drafter, about 2.6 passes | 1.6 / 1.9 | 2.3 / 2.6 |
| Exchange itself | 2.1 | 6.1 |
| Waiting for another card | 1.3 / 2.4 | 2.1 / 10.6 |
| Step | 16.4 | 37.1 |

An expert block has three exchanges, each a point where all cards wait for the slowest:

    mixer -> [sum 3072] -> experts -> [sum 768] -> norm, up, shared expert -> [sum 3072]

The trunk has 101 exchanges: 1 embedding, 40 mixers, 4 dense, 28 blocks x 2. The drafter adds 6 for each pass. With one client an exchange takes about 17 us, whether it carries 768 or 3,072 values a row. So with one client the number of exchanges matters, not their size.

In the 8 attention blocks only the R9700 works on the mixer (about 130 us) while both XTX cards wait.

Two-card layouts get fused exchange kernels and overlap for these steps in the engine. All of them require exactly two ranks, so three cards run every step separately.

### Options, by expected gain and build size

Replay: for every stretch between two exchanges take the slowest card, then add the exchange. For today's order it gives 16.45 and 37.14 ms, equal to the measured sums.

| Option | 1 client | 8 clients | Build | Verdict |
|---|---:|---:|---|---|
| Faster XTX expert kernels (time x 0.8 to x 0.6) | 3 to 4% | 8 to 16% | M, kernels | First for load |
| Joined exchange, mixer with experts | 4.6% | 5.5% | M, model graph only | First restructuring |
| Both | 7 to 9% | 13 to 20% | | |
| Latent joined with the shared expert instead | 3.2% | 2.2% | M | Worse than the one above |
| Draft from the 49,152 most frequent tokens | about 2% | about 1% | Setting and a token file | Try now; acceptance may fall |
| 12 more experts a layer off each XTX | 1% | 3% | Setting | R9700 has 2.3 GiB free at 1M tokens and this needs 2.2, so at most 8 there. Pointless once the XTX kernels are faster |
| Shared expert whole on every card | -4.5% | -1% | S | Not for decode. Good for prompts: NCK24 |
| Three-rank fused exchange, write and read | unknown, ceiling about 10% | less | L, kernels on two card types | Only after step 1 |
| Dense rows on three cards | under 1% | under 1% | Setting | Measured: 129.5 against 128.9 tok/s. Closed |
| Attention split over three cards | under 3% | under 2% | L, new gfx1100 kernels | One KV head, so each card would need the whole cache: three copies. Rejected |
| Drafter on one card | about 0 | negative | M | Its head (one third of the vocabulary) already takes 122 us on the R9700; the whole head there takes longer than the exchanges it saves |
| Drafter on the RX 6900 XT | at most 16% if free | at most 11% | XL | Needs attention, cache, head and experts on gfx1030, and it must wait for the trunk's output, so it cannot be free. Rejected |
| RX 6900 XT as expert helper | measured slower | measured slower | done | NCK22. Closed for decode |
| Layer pipeline (each card runs a third of the layers) | about -40% | up to +20% | XL | One client uses one card at a time. Needs a new scheduler and sparse attention on gfx1100. Rejected |
| Experts ordered by heat | no gain | no gain | done | NCK22 test H. Closed |

The layer pipeline and kernel-factor rows are estimates. The other percentages are from the replay.

### The joined exchange

The experts read the block's input, not the mixer's output. So both can be computed before the first exchange, and their partial sums can travel in one message:

    today:  mixer [sum] write, read, experts [sum] norm, up, shared [sum] write
    joined: mixer, experts [sum of both] write, read, norm, up, shared [sum] write

Each block has two exchanges instead of three. The numbers added are the same, so with an exact exchange the result must be byte-identical. On the 8 attention blocks the XTX cards now do expert work while the R9700 computes attention.

Memory layout: one buffer `u` of T x 3840 values. The mixer's T x 3072 come first, then the latent's T x 768. The latent starts at element 3072 T, which is row 4T at width 768, so the existing row-slice operand can address it.

Rules:

1. Decode-size steps only: no prefill rows and at most the rows for which the gather writes the reduced form today (64). Wider steps keep today's order until NCK24.
2. All ranks decide from the same batch facts. A rank never decides from its own load.
3. Off with a helper, during calibration, with streamed cache, and when any experts are off the card.
4. The exact three-rank exchange changes algorithm above 524,288 values. The joined message (at 64 rows 245,760) stays below it, as both separate messages do.
5. Buffer lifetimes follow declaration order. Expert scratch would be declared after the mixer's output is consumed, but now lives beside it. Declare in the new issue order, or mark these buffers concurrent: `u`, the latent and its codes, routes, weights, sort and expert scratch. A missed one corrupts results silently, so the test below checks overlap of byte ranges.
6. Expert blocks only. Dense blocks and mixers without an FFN stay as they are.

The drafter's block has the same shape but reads the attention's output before its experts, so it does not qualify.

### Measurements

For codex-nck13. Shipped layout, stock power, one build, gpu lease.

| # | Measure | Decides |
|---|---|---|
| 1 | Untimed step against timed step at 1 and 8 clients, with the count of launches on each card | How much is launch overhead; whether the fused exchange of step 5 is worth it |
| 2 | Wait at each exchange per step, not only averages: the slowest rank's time minus the others', on 200 steps | Whether the replay's averages hide more waiting |
| 3 | For 10, 40, 80, 160 and 320 routes on one XTX and the R9700: distinct experts, bytes read, time of both expert kernels | The kernel target. By estimate the XTX reaches about half its memory rate and the R9700 three quarters |
| 4 | A digest of the residual streams and of the route IDs on each rank after every block, 64 decode steps | Prefill shares the routes between cards. Decode does not: each card picks its own. If cards ever differ, an expert is counted twice or not at all. Must be zero before any step here, and NCK24 relies on it |

## Code Samples & Guidance

joined(T) = decode_only(batch) and T <= gather_rows and all_resident
                and not helper and not calibrating and world == 3 and exact_wire

    for block in blocks:
        junction(block)                       # write of the previous block, reads: act and route
        if block.ffn == EXPERTS and joined(T):
            mix  = row_slice(u, 0,   T, 3072)
            lat  = row_slice(u, 4*T, T, 768)
            mixer(block, act, out=mix)        # zero fill on a rank without attention
            experts(block, route, out=lat)    # router, scatter, up, down, gather; no exchange
            all_reduce_exact(u, T * 3840)     # the only exchange here
            residual_write(mix); ffn_read(act)
            out = latent_up(latent_norm(lat))
            sh  = shared_expert(act)          # this rank's rows
            all_reduce_exact(sh, T * 3072)
            residual_write(out, sh)           # done by the next junction
        else:
            todays_order(block)

The expert block's final gather needs one new field, the first row of its output, used in place of row 0.

## Files

- engines/radiance/patches/rad0126_nck06_nemochonk or a new package above it: arch/mistrallarge5/mistrallarge5.cpp (declare and step), rad_block_latent_moe.h (gather target, separate exchange), rad_block_gdp.h and rad_block_sdsa.h (output without their own exchange; the flags exist)
- arch/common/rad_block_moe_q.h only for the gather's output row
- tools/tests/patch: the recording builder of test_nck06_tp3.py

## Validation

- Without a card, with the recording builder: the exchange list is equal on all three ranks; 79 exchanges in a joined decode step and 107 in today's, with one drafter pass; no two buffers in use at the same time share bytes; today's order is unchanged when any rule fails.
- On cards: joined against today's order with drafting off, the same tokens and top log probabilities for 512 greedy tokens. A difference is a defect, not noise, because the sums are the same.
- Then the NCK07 paired test against the BF16 trunk, once, on the build proposed for release.
- Timing: three ABBA blocks at 1, 4 and 8 clients, both temperatures. No expert moves.

## Effort & Risk

The joined exchange is a graph change of a few hundred lines and no kernel. Main risk: two buffers sharing bytes.

The model's weak points: averages hide some waiting, timing itself changes the shares, and it assumes a joined message costs its size on the measured line. Measurements 1 and 2 test this.

Stop rule: drop the joined exchange only if it gains nothing beyond the spread at 1 and at 8 clients, or is slower at either.

## Standards



## Acceptance Criteria

- Faster beyond the interval at 1 or 8 clients and not slower at 1, 4 or 8.
- Byte-identical to today's order with drafting off.
- One full session of 1,048,576 tokens still fits, with all experts resident and no moves.
- Each option in the table ends as kept, rejected or closed, with its evidence.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../completed/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

2026-12-24, bigcherry-3: written from codex-nck13's per-operation timing of the shipped layout and the 2.12.1 model source. No card was used.

2026-12-25, parked. The faster expert kernels are NCK26 and the four-piece exchange ships (NCK24). One remaining step: the measurement of one step by exchange, launches and waiting on the present release (step 1), bigcherry-4. It decides whether the joined exchange is built or this item closes.

2026-12-27, taken up again by the owner; pending, not started. The parking note above no longer holds. Order: time again, XTX expert kernels, joined exchange.

2026-12-27, deferred as speed work, by the owner's order: management, deployment and clean-up first.

Owner order, 28 December 2026: finish the placement spill (PR #3998) now; the remaining decode work then waits with the model-specific speed work (beside GLM16).

## Taken over on 28 December 2026: scoring and selection in long prompts (NCK19)

- **Left:** test cases at 2,047, 2,048, 2,049, 32K, 128K, 262K and 1M scored rows with ties, signed zero, padding and causal limits, against a CPU reference. Replay `dsa_token_score_fp8_h4` and `dsa_token_select_nemo_i32` on the R9700, with scoring, selection and attention timed apart. Only for a proven limit: several blocks against one, a radix of 11, 11 and 10 bits, fused projections, a shared cache read, a split prompt pass. Grouped experts in prompts (NCK15) only if a whole expert block dominates.
- **Gates:** quality as in NCK07 and no loss of cache. The mixed cache stays with NCK04.
- **Resume:** a profile of a long prompt in which scoring or selection is the largest part. Step 1 above can show it if it includes a long prompt.

## Ideas taken from tephra, Strata and Carnelian (28 December 2026)

Owner, through the lead: take what is worth taking from [tephra](https://github.com/CrCalin/tephra) and the projects
it builds on, design it here, have it reviewed, then build and test it. All three are MIT. A port keeps their
copyright lines. Production layouts stay as they are. Read at tephra `112662b`, Strata `464a7bde8` and Carnelian
`efc077c9c`; nothing from them was run.

| Idea | Verdict |
|---|---|
| Skip zero columns in the expert down matrix | Count the zeros first (below) |
| Tile list, many experts in one WMMA launch | Already in the pinned `moe_mx_pre_kernel` |
| Lend idle KV blocks to resident experts | Already in the pinned engine (`Mover::kLendKV`) |
| Larger prompt batch | Measured below: not taken |
| Misses computed on the CPU beside the GPU | Not taken. Every production layout keeps all experts on cards, and CPU rounding differs |
| Disjoint helper and primary expert caches, saved expert heat profile | Residency only. Nothing to gain while all experts are resident |

### Zero columns in the down matrix

The down matrix is 768 rows by 4,096 columns. After the squared ReLU many of the 4,096 inputs are exactly zero,
and a zero column adds nothing, so skipping it is exact up to the order of the additions. tephra reports 84 % zeros
and stores the matrix by column to use this. It can only help when an expert has few rows: with a zero fraction z and
independent rows, the union over M rows keeps 1 - z^M of the columns. At z = 0.84 that is 16 % for one row and 75 %
for eight.

First step, no kernel: dump `*.expert_ff.q` of the last routed block on real prompts and count, per expert, the
columns that are zero in all of its rows. Stop here if decode-size experts keep more than about half of their columns.

Design, only if the count passes:

```
layout per expert: 4096 columns of 768 E2M1 values (384 B), then for each 32-column group 768 row scales
                   (same bytes as today, transposed)

decode down, one expert with M rows (M small):
    for each block of 256 output rows:
        live = []                                    # columns where any of the M inputs is nonzero
        for k in 0..4095: if any(act[r][k] != 0 for r in rows): live.append(k)
        for batch of 8 columns in live:
            load 8 column segments (256 values = 128 B each)
            for each output row n, input row r:
                part[r][n][k / 32] += decode(w[k][n]) * act[r][k]
        for each group g with a live column:  out[r][n] += part[r][n][g] * scale[g][n]
    reduce over K is in one wave-independent order, so two runs give the same bytes
```

Cost that decides it: the prompt kernel on gfx1100 and gfx1201 reads the same matrices, so both need the column
layout too (a transposed tile load), and so does the loader. Keeping two copies does not fit. The ceiling is the down
launch: about 6.4 of 37.6 ms a step at eight clients and 1.1 of 14.1 at one (the historical NCK26 timing).

Review (bigcherry-3, 28 December): count the quantised values per expert and launch, weighted by launches, at one
and eight clients, and state the gain as time (at one client at most about 6.5 % of a step even at 84 % skipped). The
bench starts with the prompt kernel in the column layout on gfx1100 and gfx1201: any loss there ends the idea. The
order of additions changes, so quality needs the paired KL check.

Test before any engine work: a one-card bench on recorded activations, today's paired dot against the column form at
1, 8 and 16 rows an expert, with a CPU reference for the values.

### Larger prompt chunk (measured 28 December, not taken)

The shipped layout on test copies, one build of the 2.13 source line, gpu0 to gpu2, one run each, no fault lines,
every code word returned. A chunk is capped by the checkpoint interval, so both `max-num-batched-tokens` and
`checkpoint-interval` were raised; a first run that raised only the batch still read in 2,048-token chunks.

| Chunk | 32K prompt, tok/s | 120K prompt, tok/s | Cache, tokens | Experts off each XTX |
|---|---:|---:|---:|---:|
| 2,048 (shipped) | 3,660 to 3,730 | 3,630 to 3,670 | 2,674,912 | none |
| 8,192 | 3,770 to 3,800 | 3,820 to 3,890 | 1,048,656 | 312 MiB |
| 16,384 | 2,570 to 3,320 | 3,570 to 3,590 | 1,048,656 | 2.75 GiB |

The 32K figures leave out each start's first prompt. 8,192 reads 2 to 6 % faster and holds 39 % of the cache.
The layout stays. tephra's faster prompt reading is not explained by its batch size on our engine.

Why the cache shrinks: the activation arena grows from 1.14 to 2.53 and 4.79 GiB a card, so the XTX cards no longer
hold all their experts. rad0126's resident rule gives the R9700 the large cache only when every card holds all of
its experts; otherwise the common split applies, one full session, and the R9700 is left with 8.3 GiB free. An
expert split that moves some experts to the R9700 may keep the cache at 8,192. Not tried.

### Design: spill experts to the card with room (28 December, for review)

Today `kv-cache-priority experts-first` and rad0126's `NCK06_RESIDENT` rule are all or nothing: when one card
cannot hold its stated share of experts, the cache falls to one full session on every card. Measured at 8,192-token
chunks: each XTX is 312 MiB short and the R9700 is left with 8.3 GiB free.

**Owner direction (28 December).** "That falling short fallback seems like a poor choice ... even falling back to a
whole session could be problematic." The design must:

1. **Degrade gradually:** move or spill only what does not fit, and give the rest to the cache.
2. **Assume no full-session floor:** say what happens when even one session does not fit.
3. **Log which condition applied and why**, including every case where a rule does not run.
4. **Derive from capability,** not from a model name or a rank count; prefer the general planner.

rad0126's `NCK06_RESIDENT` meets none of these: it runs only for `mistrallarge5` on exactly three ranks, its early
returns are silent, and it forces the cache target up to one session (`max(target, T)`).

The ownership split is used when the model graph is declared (`RadBuildCtx::expert_split`), before the arena is
known. So the planner plans with the stated split, derives a fitting one, and plans once more:

```
plan(split = stated)
u_i    = expert bytes per owned expert (one expert in every routed layer), rank i
fit_i  = floor_even((room_i - statics_i - kv_min_i - reserves_i) / u_i)   # kv_min_i: the rank's per-sequence state
if every split_i <= fit_i:  done                                          # today's plan, byte for byte
new_i  = min(split_i, fit_i)
give the remainder, two at a time, to the rank with the most spare (fit_i - new_i), ties by rank index
if a remainder is left (no rank has spare): it stays with its owner as non-resident experts, and only those move
plan(split = new)
cache  = every rank's room left after its resident experts                # not all or nothing, no session floor
```

- **A session that does not fit.** With no stated context length, use the tokens that fit and warn with requested and
  given. With a stated `max-model-len` that cannot be held, refuse and name the shortfall by card, in MiB and tokens.
  Refuse the same way when not even one prompt chunk fits.
- A change of ownership, not a second copy: each expert still has one owner, so the all-reduce sums do not change.
  Which card computes an expert changes, and gfx1201 and gfx1100 round differently: compare top log
  probabilities, not bytes. The split in use goes into the stored plan and the start log, so a replay loads it.
- Manifest field `expert-split-fit: spill | fixed`, default `spill`. `fixed` keeps the stated ownership and leaves
  the short card's surplus experts non-resident; it does not shrink the cache to one session.
- **Log, one line per start:** the rule that applied (fits as stated, moved, spilled, short context, refused) or the
  condition that kept it out (unified memory, no routed experts, stated cache or pool sizes, fleet claim, weights on
  disk, copyless residents, KV streams), with the numbers. Example: "expert split 214,214,84 -> 208,208,96: ranks 0
  and 1 short 312 MiB beside their arena".
- **Where:** beside `vram_experts_first` in `mem/vram_budget.h`, for any routed model with experts owned by rank
  and any rank count; rad0126's resident block is removed once this covers it.

Review (bigcherry-3, 28 December): run the case with a hand-written split first, no code (done, below). Reuse
`vram_budget_suggested_experts`; keep at least the model's top-k on every card and the mover's spare slots; run the
kernel refusal check on the new split; order the cards by the stated split; leave out helper cards; check whether a
tuning key holds the local expert count; key the stored plan on the stated split and mode. The review proposed
`fixed` as the default with a warning only; the owner direction above replaces that.

Card-free tests: the split function (fits: unchanged; one card short: moved; no spare anywhere: only the surplus
non-resident; less than a session: tokens reported; stated length not held: refused; even counts; sum kept; two, three
and four ranks), one log line for each condition, and a recording-builder test that the second plan is made once.

### Placement implementation and validation (codex-nck13, reviewed GO by bigcherry-3)

Compute an ownership proposal from a complete fixed measurement. At the experts-first decision use each rank's own measured arena, statics, reservations, mover spares and routed weight footprint including device-resident draft experts. Reserve per-sequence state and try one prompt chunk per session or the explicit length, whichever is larger. With no stated length, retry with a single chunk only when the per-session floor cannot fit. Warn when this reduces context. Keep at least the even top-k ownership minimum. Where not all experts fit, keep as many as possible on each card and give remaining room to KV. Use actual KV probes. Report the shortfall by rank and refuse an unsatisfied stated length or a cache smaller than one prompt chunk. Log the reason when the rule is excluded.

Keep the authored expert split in the native snapshot and key it with the fit mode. Store a distinct effective split for admission. Pair cards using the original split before applying the effective decision on every launch, including replay. With spill enabled and spare capacity elsewhere, transfer pairs to the largest spare in rank order, preserving total ownership. Validate the candidate against kernel restrictions. Retain both the first receipt and its inputs. Wait for the cards to return to the original VRAM baseline, announce another measurement and re-declare once, independently of the pool-change allowance. If the second process or receipt fails validation, warn and keep the first measurement. Honour a stop request immediately. Compare (non-resident expert count, negative cache tokens) lexicographically. Keep the first receipt on a tie or loss and never measure a third split. Only then size the host pool. Print both scores when comparing plans. Store the original shortage alongside the effective split and report the decision, counts and context on each start, including replay. Quality runs apply the same per-card budget without arming a serving plan.

Open work for layouts with helper cards remains separate. They retain the existing all-or-nothing rule and log why redistribution was skipped.

Check 2–4 ranks, fully resident, partially resident, fixed, uneven, no spare, short chunk, stated context, excluded cases, second receipt worse, stored replay and card ordering. Compare existing shipped plans before retiring NCK06_RESIDENT. Check one genuinely short test copy (8,192 chunks, no pass cap) and compare with the hand split, known answers and top log probabilities.

### Placement results, 28 December 2026

Radiance stock lane `770bc3a82131413279d755f562908a40`, source `d1b5b5eb1`, two XTX cards and one R9700.
Three fresh measurements and starts, no pass cap. The 8,192 cases also set the checkpoint interval to 8,192.

| Prompt chunk | Requested → effective | Weights per rank (MiB) | KV per rank (MiB) | Shared tokens |
|---|---|---|---|---:|
| 2,048 | 214/214/84 → unchanged | 21620/21620/9141 | 181/181/21715 | 2,674,912 |
| 8,192 | 214/214/84 → 208/208/96 | 21065/21065/10250 | 181/181/19083 | 2,349,616 |
| 8,192 | 208/208/96 → unchanged | 21065/21065/10250 | 181/181/19083 | 2,349,616 |

Both shipped `plan.json` files matched the earlier W2A8 run byte for byte (SHA-256 prefixes
`6b08faa21155` and `a300b16076a2`). At 8,192 the planner measured a 401 MiB shortage per XTX
beside the reserved cache and mover slots. It preferred zero missing slots and 2,349,616 tokens
over 266 missing slots and 2,486,688 tokens. The split survived the host pool refit from 8,192 MiB
to zero. All three starts kept all experts resident.

Greedy completions of “The capital of France is”, and the same for Italy and Japan, gave Paris, Rome
and Tokyo on every start. The automatic and manual 8,192 runs returned identical text and top-five
log probabilities at all 24 generated positions (three choice records, SHA-256
`dda65796cf82bfba361bef39a67c84ced69ce681d8cb7a93f89f327179114db1`).
The next NemoChonk KL quality run must check the `expert split` log line and verify full residency.
The host tests cover quality admission. These three starts used normal serving and tested placement and correctness only. The throughput figures below belong to the earlier hand split.

### Hand split at 8,192 and the arena breakdown (28 December)

**Hand split 208/208/96, 8,192-token chunks, test copy.** All experts resident, cache 2,349,616 tokens (214/214/84:
1,048,656; shipped 2,048 chunks: 2,674,912). 32K prompts 3,710 to 3,810 tok/s (shipped 3,660 to 3,730), 120K 3,790
to 3,950 (3,630 to 3,670). Decode, 128 and more tokens: one client 263 to 287 tok/s, eight 864 to 933 (shipped on the
same build 279 to 286 and 838 to 923). One start each, known answers correct, no fault lines. The spill is worth
building.

**What the arena holds** (`--debug-graph` buffer plans, 2,048 / 8,192 / 16,384). XTX transient peak 1.07 / 2.16 /
4.33 GiB, R9700 1.04 / 2.32 / 4.39; persistent 49 / 121 / 217 MiB; scratch 24 / 96 / 192. The transient figure is the
packed peak of live buffers. Largest, MiB:

| Buffer | 2,048 | 8,192 | 16,384 |
|---|---:|---:|---:|
| Expert up output `mistrallarge5_moe.egu` (chunk x 10 slots x 4,096, BF16) | 160 | 640 | 1,280 |
| Expert activations `.eff.q` (E4M3) | 80 | 320 | 640 |
| Routed down output `.edn` | below the list | below the list | 240 |
| `wres` | below the list | below the list | 288 |

The plan lists only the largest buffers; the rest is not itemised. The vision tower's buffers share the same space
and add nothing.

**Why it is that large.** The NemoChonk graph never sets the routed pass size (`NemoChonkMoe::Config::rows` stays 0),
so one pass is the whole chunk and every expert plane is chunk x 10 slots on every card. `MoeQ` already loops over
passes, and `qwen4exp_fp8` and `flint` cap a pass at 2,048 rows. Each card also allocates all 10 slots a token while
it owns 214 or 84 of 512 experts; the used share was not measured.

**Design: cap the NemoChonk routed pass at 2,048 rows.** `mc.rows = min(max_tok, 2048)` for the main routed block.
Shipped chunks of 2,048 keep one pass and the same plan. From the shapes, not measured: about 0.7 GiB a card less at
8,192 and 1.7 GiB at 16,384. (Measured below and not taken.)

**Measured and not taken, 28 December** (rad0126 edit `moe-pass`, removed again). The cap is correct and saves the
memory, but takes away the speed that is the only reason to use a larger chunk. Read in the composed source: each pass
gathers its down rows into the chunk-sized latent at its own offset and the all-reduce is asked with the whole chunk;
with more passes the route report samples the last pass alone.

Quiet host for the capped runs, one start each, first prompt of each start left out:

| Run (split 214,214,84 unless said) | Arena, dearest card | Cache tokens | 32K, tok/s | 120K, tok/s |
|---|---:|---:|---:|---:|
| 2,048, earlier build | 1.14 GiB | 2,674,912 | 3,657 to 3,727 | 3,627 to 3,672 |
| 2,048, build with the cap | 1.14 GiB | 2,674,912 | 3,676 to 3,690 | 3,652 to 3,665 |
| 8,192, no cap | 2.53 GiB | 1,048,656 | 3,766 to 3,799 | 3,823 to 3,893 |
| 8,192, no cap, split 208,208,96 | 2.53 GiB | 2,349,616 | 3,710 to 3,810 | 3,786 to 3,954 |
| 8,192, capped at 2,048 rows | 1.71 GiB | 2,590,624 | 3,585 to 3,587 | 3,557 to 3,574 |

The arena column is the dearest card (at 8,192 capped: XTX 1.55, R9700 1.71 GiB). Decode was about equal in all runs
(one client 263 to 287 tok/s, eight 825 to 933). Known answers were correct in every request; no fault lines.

- Capped 8,192 reads 5 % (32K) and 8 % (120K) slower than 8,192 without the cap, and about 3 % slower than 2,048 with
  a smaller cache. Nobody would choose it. No shipped layout uses more than 2,048.
- **8,192 without the cap is the placement spill's case and its card test:** the hand split reads 1 to 5 % faster than
  2,048, decodes the same and keeps 88 % of the cache. The spill makes that split automatic.

**Design, not built: size the expert planes by what a card owns.** Not worth building.

- The hard bound does not shrink. A token's 10 experts are distinct, and even the card with 84 of 512 experts can own
  all 10, so a pass can need `rows x 10` slots on any card. Repeated text routes many tokens to the same experts, so
  an average share is not a safe size.
- A smaller plane therefore needs an overflow path: count each card's routed slots after the sort and run the up,
  activation and down launches over ranges of experts that fit. The offsets are only on the device, so this adds a
  read-back or a kernel that walks the ranges.
- The gain is small for a 2,048-token chunk: `.egu` 160 MiB plus `.eff.q` 80 MiB. Sized at 1.5 times the mean share (214 of 512:
  63%; 84 of 512: 25%) that saves about 90 MiB on an XTX and 180 MiB on the R9700, computed, not measured.
- Other graphs: `qwen4exp` (Flash-Next) already caps its pass at 2,048 rows and its layout runs one rank, which owns
  every expert. Glimmer has no routed experts. Neither has the whole-chunk expert pass.

## Change Log

- 2026-12-23T14:53:32.574047+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T14:54:54.625000+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T10:19:12.643125+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.471494+00:00 (state-transition): State: pending → deferred
- 2026-12-27T04:25:38.266825+00:00 (state-transition): State: deferred → pending
- 2026-12-27T12:20:52.539667+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:23:38.797769+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.196306+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:53:46.744534+00:00 (updated-by): Updated: order=2, priority='P0', section:notes
- 2026-12-28T23:40:36.434495+00:00 (updated-by): Updated: order=11, priority='P2'
- 2026-12-29T10:24:21.851311+00:00 (updated-by): Updated: order=12
