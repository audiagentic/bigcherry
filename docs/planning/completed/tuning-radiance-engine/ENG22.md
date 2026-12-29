---
id: ENG22
order: 9
plan: tuning-radiance-engine
state: completed
created-at: '2026-12-22T14:37:54.132438+00:00'
breadth: ''
skill: ''
created-by: bigcherry-1
priority: P1
work: L
---

# Drafting per model: best method for each, upstream features first, patch or extend where they stop short

## Description

After #4011 the Glimmer short block completed the original workload. Greedy text differs under load. Keep production at seven drafts while checking repeatability and output distribution. Use existing engine controls before considering extensions.

Owner 2026-12-23: use the best drafting method for each model; use upstream features, and patch or enhance them where they fall short; research current techniques, including what other engines do. Aim: more tokens a second at 4 sessions first, then 1 and 8, with no load made worse and the same output distribution. Takes over ENG18's drafting stages (1, and the drafting part of 3 and 4); GLM13 (overlapped drafting) is part of it since 28 December.

## Steps

1. Research (codex-nck13, no cards): per drafter type (DFlash2 block, serial MTP head) the current best methods: variable and per-sequence depth, confidence or acceptance gating, trees, load-aware depth, overlapped drafting and verify, lookup hybrids, drafter placement. Read how other engines do it. Notes go in the team scratch folder outside the repository; this item records only our own description of each method, with no reference to another project or its code.
2. Map (codex-nck13): for each method and each model: upstream option that does it / upstream does part of it / missing. Read the engine source to confirm which drafter types each option acts on; prove it from a start log or counters.
3. Collect the baseline only for the layout under test, paired with its proposed change. Use 4, 1 and 8 clients, predictable and miss-heavy prompts and several seeds. Record ms/step, accepted drafts/step and tokens/s. Separate draft and verify time where available.
4. Hold Glimmer short blocks pending diagnosis. The remaining candidates are Flash-Next, the 27B and Qwen4. Screen each candidate from stock counters before starting a second arm. NemoChonk is decided.
5. For each gap with a measured or computed gain: design and pseudocode here, lead ok, then a patch or component change, one method a PR.
6. Ship config changes per model; record the chosen method and why in the config comment.

## Detailed Solution & Technical Design

### Production choices and evidence

These are the five current layouts on Radiance 2.13. Prior measurements guide the order. Check any proposed change on the current layout before shipping it.

| Layout and status | Shipped | Evidence and remaining question |
|---|---|---|
| glimmer15-tp3-iq8r-bf16i8 · Hold | DFlash2, 7, hybrid off, block verification | The three-card short block failed under load. See the 29 December result below. The idle card assumed by GLM13 now serves the model. |
| flashnext-4gpu · Test | Serial MTP, 3 | [November measurements](../../../evidence/2026-11-20-eng05-mtp-depth/README.md) found no gain from the adaptive window at ceiling 4 and a loss at 5. Fixed 4 beat 3 by 4.5% alone and 9.5% at 256K, tied at six and did no better at eight. Test whether the load controller with ceiling 4 keeps four alone and cuts to three under load. Its default load threshold is five sequences. Check actual rounds at four and eight. |
| qwen27b-tp3-long-q8 · Test only on a signal | DFlash2, 7 alone and 3 from two, hybrid off | [December measurements](../../../evidence/2026-12-09-eng18-drafting/README.md) at eight clients gave 393 tokens/s with seven fixed, 396 with adaptive window and depth zero, and 626 with the short block. The acceptance gate at 2.0 gave 65 alone and 330 at eight. Leave it out. Only the window on top of the shipped 7/3 remains open. |
| qwen4-tp2-xtx-iq8r · Test only on a signal | DFlash2, 3, hybrid off | Four drafts did not fit. The adaptive window can reduce verification while still paying for three proposals. Checkpointing the draft window restores state independently. |
| nemochonk-tp3-xtx · Decided | Serial MTP, 3, adaptive window, coupling on and block verification | [22 December](../../../evidence/2026-12-22-nemochonk/adaptive.md) found 3.00/2.10/1.33 mean verified drafts at 1/4/8 clients. With the wider kernel, greedy throughput was 186/360/471 against fixed 185/346/416 tokens/s. Sampled solo was 1.8% lower. Ceiling 5 did no better. Keep adaptive at 3. No run. |

The scheduler in `core/sched/scheduler.cpp` enables adaptive windows for both kinds. The block drafter proposes the whole block before the cut. In `core/engine_draft.cpp` the serial head can stop early. Its load rule does not choose the DFlash2 cut. The adaptive depth and window controllers exclude each other. Check `core/config.cpp` for coupling and verification constraints. Greedy-only requests cannot establish that a sampled confidence cut ran.

### Screen before changing settings

After RSC44 use one stock start per candidate, with repeated matched rounds at 4, 1 and 8 clients. Keep prompt classes and sampling modes separate. Use per-position reached and accepted counts to estimate yield at each shorter depth. For Glimmer the break-even time at three drafts is the stock step time multiplied by E[3]/E[7]. Compare with measured costs at the corresponding row count. Use the same layout and load. If a cost or a fourth proposal is unobserved, report the missing input and use comparable prior measurements where available. Never extrapolate a fourth acceptance probability from three positions.

Run B only where the projected gain exceeds control spread. Complete B A only on a signal from A B. Keep the build, power, placement, slots and cache budget fixed. Check the short block in the start log. A screen permits a comparison, never a production change by itself.

For adaptive windows use the share of `draft_metrics.verify_depth_counts` below the active ceiling, excluding final partial steps. On the 27B depths 4–6 alone or 1–2 with several active sequences prove cuts. Stock may omit the counter. A fall in positions reached alone can be caused by rejection.

One decision rule for every model: the number of drafts a sequence carries is what maximises accepted tokens per millisecond at the current load. Its inputs are measured at run time (step cost by row count, per-position acceptance of that sequence); no hand-picked thresholds, so prefer upstream modes that learn their costs, and where a threshold option exists (draft-min-accept) derive it from the measured costs or treat that as the enhancement to patch.

Default stays as shipped until a screen passes. Failure behaviour: an option the drafter does not support must refuse or log, never silently do nothing; where it is silent, report it in step 2. Changes go through managed patches or our components.

### 29 December 2026 · Glimmer short block stopped

Release 2130.8.0, three cards, layouts at 98ed74fc7. The ENG22 harness ran stock A1 and then B1 under separate quiet leases. Both had 2,428,464 KV tokens and stock power. The only YAML difference was `draft-short-from: 2`. The engine confirmed four rows with three drafts from two decoding sequences.

At eight clients the sampled stock counters gave median three-draft break-even times of 39.95 ms for pattern and 41.49 ms for creative. Four clients at seven drafts also occupy 32 rows. Using their 36.01 and 36.35 ms as proxies suggested gains of 11% and 14%, above the respective 9% and 8% across-seed ranges. That justified B1. Equal row counts need not cost the same at different concurrency.

| Clients | Pattern A1 / B1 | Creative A1 / B1 |
|---|---|---|
| 4 | 333.6 / 354.0 | 321.7 / 340.9 |
| 1 | 146.6 / 146.3 | 144.3 / 144.3 |
| 8 | 435.2 / failed | 400.9 / unrun |

These are median aggregate tokens/s for sampled seeds 7, 41 and 101 at temperature 0.8, 256 tokens per request. A1 completed 24/24 rounds. B1 completed 17, including the eight-client greedy pattern round. The first sampled pattern round at eight clients (seed 7) ended with a truncated stream. Device 2 reported a fatal page-not-present fault in `r4dchain_attn_decode<8,16,128,16,16,0,3429939,1,4>`, 8,192 bytes below argument +8. The packet reports num_seqs=8, q_len=8 and a cu_q pointer. The longest sequence has eight rows, while a pure short step has at most four. This suggests a mixed batch near the long/short transition.

A candidate explanation is an invalid block table entry. A layer block occupies 16 × 392 = 6,272 bytes. Index −1 at the first layer would start in the faulting page. The comment above block_begin in core/sched/scheduler.cpp describes rejected long-block rows whose slots become −1 after rollback. KV stores drop negative slots. The packed decoder reads the block table without a negative-index check. A negative store slot alone does not establish a negative table entry for a readable row. Check both full and windowed tables in a scheduler test before another trial.

The greedy comparison is **A1 against B1 only**, matching prompt and stream. Both single-client hashes matched. At four clients all 4/4 hashes differed for each prompt class. At eight clients 7/8 differed for pattern. Each arm ran each greedy input once. Neither arm has a within-arm repeat, so these differences do not establish wrong output or stock nondeterminism. The device fault alone stops the trial. Stop here. No reverse pair or speed claim. Require a diagnosis, clean completion and output checks before reconsidering this setting.

### Exposure of the production 27B

The short DFlash2 block and chained decoder family are shared. The faulting specialization is specific to Glimmer’s R9700 windowed attention. See `libr4d-bc/attn_h128_gqa16_b16.inc` (BC_G16W) and the template parameters in `rad0056_b16i8_kv/bc_b16_decode_impl.h`. It has head dimension 128, GQA 16, page 16 and WIN=1. The 27B main decoder uses head dimension 256, GQA 6, page 16 and WIN=0 through `b16_page16_launch` in `rad0056_b16i8_kv/patch.py`. Its chain entry is in `bc_kv_rows.h`. The 27B shares the scheduler path and the unguarded table read. Different geometry does not rule out the same issue. In a later layer a negative index could land inside the pool and read another layer’s data without a fault. The 37 loads do not test for silent reads. No wrong 27B output has been established. Keep production unchanged.

[Gate E records](../../../evidence/2026-11-24-gate-e-runs/README.md) matched to the tested layout YAML at each release tag after #2522 gave 37 passing load records across 36 distinct releases. Each had eight-request throughput, zero reported load failures and `draft-short-from: 2` in the tagged layout. 2110.3.0 appears twice.

| Layout | Releases with matching records |
|---|---|
| qwen27b-tp3-q8 | 2110.0.0, 2110.2.0, 2110.3.0, 2110.9.0, 2110.11.0, 2110.13.0 |
| qwen27b-tp3-q8 | 2120.0.0, 2120.1.0, 2120.2.2, 2120.2.4, 2120.2.5, 2120.2.6, 2120.3.0, 2120.3.1, 2120.4.0, 2120.5.0, 2120.6.0, 2120.6.2, 2120.6.4, 2120.8.0, 2120.8.3, 2120.9.1, 2120.10.0 |
| qwen27b-tp3-q8 | 2121.0.0, 2121.0.1, 2121.1.0, 2121.1.1, 2121.2.0, 2121.3.0 |
| qwen27b-tp3-long-q8 | 2130.1.0, 2130.3.0, 2130.4.0, 2130.5.0, 2130.6.0, 2130.7.0, 2130.8.0 |

The 2130.6.0, 2130.7.0 and 2130.8.0 engine logs also confirm short blocks and chaining enabled, with no GPU memory fault reported in the checked 27B runs. These are successful load checks, not per-launch traces or proof that every workload is safe. No new 27B start or production layout edit.

### Rank agreement before speculative advancement

The R9700 guarded window attention on stock Glimmer observed 39 invalid page checks. The first was table index 25, value −1, for a 402-token span with 16 tokens per page. The shipped 27B short-block setting had zero hits in 51,072 guarded launches. The counter advanced on replay and was sampled twice after the final response. Absence of a page fault does not establish agreement.

A private host probe compared live StepSlots on every rank after ADV_ACCEPT and ADV_BTAKE. On stock Glimmer rank 2 first disagreed with rank 0 on proposal 2 at equal context 241. Later, the same sequence accepted three drafts on rank 0 and two on rank 2, leaving contexts 322 and 321. Uncoupled token verification also diverged. The host uses rank 0 to commit and size the next table, while ADV_TRUNK uses the local context. A larger local context can therefore outgrow that table. Instrument the first such overrun to distinguish this explanation from any independent staging defect.

The existing exchange precedes local token selection. The selected IDs do not exist yet at that exchange. Use the existing cross-device stream event and pinned copy primitives immediately before the advance consumers. Keep IDs as int32. No peer mapping, numerical reduction or model-specific condition.

The stock sample diverged on three of 41 requests and did not recover before those requests ended. The uncoupled token check also diverged on 38 of 5,596 comparisons, with up to two sequences at once. In the greedy run the only disagreement spanned steps 108–117. Rank 2 was ahead at 387 versus 386 tokens. The first guard report followed this interval, with 417 tokens used and only 416 covered. The asynchronous report has no exact step stamp. This is consistent with a local context running ahead of the table even without random draws.

| Upstream call | Input from rank zero | Consumer |
|---|---|---|
| 714, 718, 1203 | All sampled rows in tok_buf before any draft pass | ACCEPT then HIST |
| 813 when rd > 0 | First proposal at each row's declared pitch | ROUND |
| 902 | First proposal for each live drafting row | TAKE |
| 1301 | Active width of each pitched proposal and optional tree parents | BTAKE |

    if only one rank or no active rows: use the existing advance
    on ACCEPT poll previous acceptance frames, each rank has its own completion
    reserve the next frame in the acceptance or proposal ring
    on wrap retire all readers before reusing any event or memory
    rank zero copies int32 IDs and optional parents into pinned storage, records ready
    other streams wait for ready and consume the same proposal rectangle
    for ACCEPT also replace local picks so the history pass sees them
    advance on each stream, snapshot accepted slots and record completion
    on a completed acceptance frame fail on unequal context, count, head or token

TRUNK, BLOCK and CTXTREE need no exchange. The diagnostic page guard remains private. Production kernels and layouts stay unchanged. Test empty advances, divergent picks and proposals, pitched tree parents and repeated wrap on the host. Require zero disagreements and zero invalid pages over 30 sampled rounds each on Glimmer and 27B. Check ten greedy Glimmer rounds and five adaptive NemoChonk rounds. Compare decode cost at one and eight clients. NemoChonk uses the mistrallarge5 plugin and its three serial passes exercise ROUND and TAKE across both architectures.

### Glimmer after #4011 · 29 December 2026

Fresh stock lane at `6f8cea110`. The ENG22 driver ran A1 then B1 under separate quiet leases. Each completed the original 24 rounds in order, including the eight-client pattern request at seed 7 that previously failed. Each returned 104 streams of 256 tokens. Both used stock power, the same three ranks, 2,428,464 KV tokens and a 10,770 MiB host pool. Only `draft-short-from: 2` changed. The engine confirmed three drafts in four rows from two decoding sequences. Neither run reported an acceptance disagreement or GPU fault. The production check compares context, head, acceptance counts and first token against rank zero as frames retire. It does not count invalid page accesses.

Sampled medians over seeds 7, 41 and 101 at temperature 0.8. Each pair gives stock / short. Acceptance counts cover all sequences per generation step. Separate draft and verify times were unavailable.

| Clients | Prompt | Tokens/s | Decode ms/step | Accepted/step | Greedy hashes equal |
|---|---|---:|---:|---:|---:|
| 4 | Pattern | 340.6 / 353.8 | 35.73 / 26.80 | 10.77 / 7.68 | 0/4 |
| 4 | Creative | 320.7 / 341.4 | 35.56 / 26.91 | 9.87 / 7.28 | 0/4 |
| 1 | Pattern | 147.0 / 146.9 | 22.75 / 22.75 | 2.74 / 2.74 | 1/1 |
| 1 | Creative | 144.8 / 144.6 | 22.81 / 22.82 | 2.61 / 2.61 | 1/1 |
| 8 | Pattern | 452.1 / 499.3 | 53.29 / 35.74 | 22.77 / 15.24 | 1/8 |
| 8 | Creative | 402.8 / 478.5 | 52.38 / 35.40 | 18.80 / 14.35 | 0/8 |

At eight clients the gains of 10.4% and 18.8% exceeded stock seed ranges of 8.4% and 7.6% of the median. This warrants a reverse pair. Greedy hashes compare corresponding streams across settings. Agreement among cards within a run does not establish equal text across settings. Keep seven drafts pending repeats and an output distribution check.

### Flash-Next load control · first start on 29 December 2026

The same fresh lane and 24-round workload on `flashnext-4gpu` returned 104 complete streams with the shipped three serial drafts. Eight slots, 524,288 KV tokens, 12,034 MiB host pool and stock power. Sampled medians in pattern / creative order follow.

| Clients | Tokens/s | Decode ms/step | Accepted/step |
|---|---:|---:|---:|
| 4 | 183.7 / 166.5 | 50.16 / 49.01 | 5.53 / 4.65 |
| 1 | 124.4 / 112.0 | 19.52 / 19.44 | 1.52 / 1.26 |
| 8 | 267.1 / 248.1 | 64.71 / 64.66 | 10.22 / 9.23 |

The ENG22 load arm requested a ceiling of four with adaptive depth, load control and traversal verification. The measuring engine refused startup before any request. No loaded kernel plugin declared `mtp_couple_propose`. The model uses the qwen4exp_fp8 plugin. The configured `server.kernels` list omits `spechub`, which exports the coupling operation. The engine listed that library as available and unloaded. A separate private pair needs the same provider on both sides. Keep the shipped setting. This refusal gives no timing or depth evidence for the load controller.

### Glimmer reverse pair · 29 December 2026

B2 then A2 finished 24/24 rounds each with the same settings and budgets. Across A1, B1, B2 and A2 the engine reported no rank disagreement or GPU fault in 96 rounds and 416 streams. The table uses the same sampled medians as the first pair, reported in stock / short order.

| Clients | Prompt | Tokens/s | Decode ms/step | Accepted/step | Greedy hashes equal |
|---|---|---:|---:|---:|---:|
| 4 | Pattern | 335.4 / 359.0 | 35.60 / 26.91 | 10.51 / 7.83 | 1/4 |
| 4 | Creative | 316.6 / 342.0 | 35.51 / 26.85 | 9.70 / 7.20 | 0/4 |
| 1 | Pattern | 146.9 / 146.8 | 22.73 / 22.76 | 2.74 / 2.74 | 1/1 |
| 1 | Creative | 144.9 / 144.9 | 22.76 / 22.80 | 2.61 / 2.61 | 1/1 |
| 8 | Pattern | 444.0 / 500.2 | 53.79 / 35.43 | 22.57 / 15.29 | 1/8 |
| 8 | Creative | 407.6 / 474.8 | 52.82 / 35.78 | 18.90 / 14.15 | 0/8 |

The eight-client gains repeated at 12.7% and 16.5%. At four clients both pairs improved, with some gains inside the seed range. Solo throughput moved by less than 0.2%. At eight clients the two stock runs matched on 12/16 greedy streams and the two short runs on 11/16, against 1/16 across settings in each pair. At four clients each within-setting comparison matched on 3/8. Both solo streams matched throughout. The eight-client differences across settings need an output distribution check before any rollout.

### Flash-Next with the coupling provider · 29 December 2026

Adding only `spechub` before `libref` in both private kernel lists resolved the refusal. Stock then load completed 24/24 rounds each on the same build, with 104 complete streams per start. The engine confirmed coupled MTP with four rounds available and completed traversal verification on device. The adaptive rule started at one draft and applied the load rule from five sequences with a minimum of two.

**Exclude this pair from performance decisions.** Both requested 524,288 KV tokens and kept eight slots, 72 checkpoints and a 12,034 MiB host pool. The engine allocated 131,072 versus 131,075 four-token blocks (524,288 versus 524,300 tokens). Both reported 5,655 resident engine experts and helper counts of 9,723, 9,723 and 1,583. Matching counts alone cannot establish the same placement. These are raw sampled medians in stock / load order.

| Clients | Prompt | Tokens/s | Decode ms/step | Accepted/step |
|---|---|---:|---:|---:|
| 4 | Pattern | 180.6 / 199.9 | 49.67 / 48.65 | 5.39 / 6.27 |
| 4 | Creative | 169.5 / 197.0 | 50.46 / 49.28 | 4.95 / 6.35 |
| 1 | Pattern | 124.4 / 132.8 | 19.53 / 18.82 | 1.52 / 1.67 |
| 1 | Creative | 112.1 / 136.9 | 19.44 / 18.85 | 1.26 / 1.71 |
| 8 | Pattern | 265.2 / 297.8 | 65.86 / 68.26 | 10.44 / 13.55 |
| 8 | Creative | 247.5 / 288.9 | 64.71 / 69.52 | 9.36 / 13.52 |

The final engine log counted 2,381 drafting steps, 3.150 rounds/step and 3.023 drafts/row. Depths two, three and four accounted for 32.4%, 32.9% and 34.7% of rows. Zero lawless rows. The host waited 4,488 times, averaging 23.93 ms, with two waits ending blocked. Online calibration counted 703 four-sequence and 647 eight-sequence steps. Over all eight rounds at each load, proposals divided by first positions reached gave 2.66, 2.66 and 3.28 at one, four and eight clients, versus 3.00 throughout on stock. These are per-row counts. The logs did not split serial rounds/step by concurrency, so a fixed cut to three at eight is unproven.

Greedy hashes matched 2/2 solo, 0/8 at four and 0/16 at eight. Coupling changes seeded draws. Keep stock. A further comparison needs matched physical cache capacity and placement, per-step depth tracing, repeated controls and an output distribution test.

### 29 December 2026 · Glimmer output and Flash-Next reverse order

See the [measurements and decision rules](../../../evidence/ENG22-law/README.md). Glimmer short drafting is ready for owner evaluation in `layouts/radiance/test/glimmer15-tp3-iq8r-bf16i8-short2.yaml`. It requires 2130.9.0 for rank agreement. Production stays unchanged.

The initial greedy gap exceeded stock. A follow-up reference without drafting passed the predeclared 10% guard. At matched near ties the short/stock distance ratios were 0.853 for the mean and 0.925 for p95. The full sampled comparison rejected one raw cell after correction. A separate 4,000-seed replication of that cell found p = 0.910 for the raw TV and 0.180 for the two selected token IDs combined. Keep both results. No equality claim.

Flash-Next load then stock on 2130.9.0 repeated the throughput direction at every load. The four-client pattern and creative gains were 15.0% and 11.7%. The same 12-token cache difference remains. The combined settings are worth an output check. Compare two stock starts and load with the same coupling provider and the raw and grouped permutation procedure before considering any promotion.

### Flash-Next sampled checks on 2130.9.0

The 200-seed pilot stopped at the fourth prompt, position six (stock A versus load, grouped Holm p = 0.0128). The two stock starts also exceeded their permutation limits. RV9885 fixed a separate comparison with fresh starts in stock, load, stock order and 1,000 new seeds per prompt and arm. No pilot draws entered that comparison.

The stock grouped mean passed (p = 0.08079). Against pooled stock the raw and grouped mean TV p-values were 0.75162 and 0.64424. No cell rejected across 128 Holm tests. The fixed five bins at the flagged position gave TV 0.0185, p = 0.39616. All 12,000 replies ran with zero unspeculated rows. See [both experiments and the speed pairs](../../../evidence/ENG22-law/README.md). The test layout `flashnext-4gpu-load` preserves the measured hand-off and stock power. The throughput result does not cover the two lanes added to production in #4024. Production is unchanged by ENG22.

### Two-lane follow-up on 2130.9.0

RV9886 supersedes the original Flash-Next test layout settings. With production power and lanes of 4 and 32 rows in A, the adaptive B configuration with 5 and 32 rows improved median sampled throughput 6.5% to 22.7% in both orders at 1, 2, 4 and 8 clients. The two solo greedy hashes matched in all starts. Concurrent greedy throughput changed by −3.15% to +8.56% on one round per prompt and load per start. In separate eight-client diagnostics B exceeded 32 rows on 11/106 and 8/105 decode steps. All helpers enabled both lanes on all starts. The [two-lane results](../../../evidence/ENG22-law/README.md#flash-next-with-two-helper-lanes) include the fresh production startup check and the unrelated host power profile refusal. Only the test layout changed. Production remains an owner decision.

## Code Samples & Guidance

```
# the rule the methods are judged against, per scheduling step
for seq in decoding:
    p[i] = running acceptance at draft position i for seq          # from committed steps
    E[k] = 1 + sum_{i<=k} prod_{j<=i} p[j]                       # tokens if k drafts are verified
choose k[seq] to maximise  sum_seq E[k[seq]] / T(rows = sum_seq (1 + k[seq]), drafter_cost(max k))
    greedy: add one draft to the seq with the best marginal gain while the ratio rises
    T is the measured step time by row count, including the kernel tile each row count opens
if all k == 0: plain step; probe a drafting step every N steps so p and T stay measured
```

```
screen(model, option):
    A = stock_rounds(loads=[4, 1, 8], prompts=[pattern, creative], seeds=[7, 41, 101])
    if no projected gain above repeat spread: return keep_stock
    B = matched_rounds(option)
    if signal(A, B): repeat in reverse order
    else: return keep_stock
    pass  = tok/s up beyond repeat spread at some load and down at none
    law   = greedy output equal to baseline, else sampled-law test the option documents
```

## Files

`layouts/radiance/production/*.yaml`, `tools/lab/radiance/eng22-arm.sh`, `eng22_baseline.py` and `eng22-arms.md` in the same folder. Record results in `docs/evidence` and the affected model page. Read engine sources from the pinned tree. Use managed patches or components only for proven gaps.

## Validation

Smallest disproving test per method before any patch: from recorded per-position acceptance and measured step costs, compute offline what the method would have chosen and the tok/s it implies; drop it if the computed gain is within repeat spread at every load. Card screen only for methods that survive. Stop rule per model: after upstream options and any patch that passed the offline test, stop. Output law must be unchanged.

## Effort & Risk

L. Risks: acceptance depends strongly on the prompt (use several prompts and seeds, compare ms/step and accepted/step); verify shape changed greedy text on Qwen4 and this is unexplained.

## Standards



## Acceptance Criteria

Every shipped model has a recorded choice of drafting method with 1/4/8 numbers; adaptive behaviour is shown to act (counters) wherever configured; no load slower than before; gaps are either patched, or listed with the computed gain that was too small or the reason.

## Notes

Steps 1-2 done card-free (2026-12-23, source reading; nothing launched, so runtime activation is unproven).
- Block drafter: adaptive window does act. It drafts the full block, then each sequence verifies its own prefix, so per-sequence depth already exists and is not a patch. It saves verify rows, not drafting. Adaptive verify widths can change rounding even at temperature 0.
- Block drafter: draft-min-accept and draft-short-from act. draft-depth-load is accepted but does not drive the block cut; that silent no-op should warn or be fed calibrated acceptance and row cost.
- Serial MTP: draft-depth adaptive with draft-depth-load and the adaptive window act; draft-min-accept is ignored. draft-depth adaptive cannot combine with the adaptive window or block verification.
- NemoChonk already ships the adaptive window.
- The December screen order is superseded by the production table above.
- Patch candidates, each needing its offline replay first: more than two block shapes chosen by measured throughput; acceptance gate boundary derived from measured cost; lookup proposals chosen before the step is issued ahead; a separate drafter placement (only if a critical-path bound shows a gain).

The 25 December deferral ended on 28 December. The scripts from #3721 now include the Glimmer short block and the Flash-Next four-draft ceiling. No live measurement is implied by the source review.

**Closed 29 December 2026.** The choice for each production model:

| Layout | Drafting now | Basis |
|---|---|---|
| flashnext-4gpu | Serial MTP, adaptive depth up to four, load rule on, traversal verification | 6.5 to 22.7 % more sampled tok/s at 1, 2, 4 and 8 clients in both orders; output check passed. In production by the owner's approval (#4033) |
| glimmer15-tp3-iq8r-bf16i8 | DFlash2, seven drafts alone and three from two clients | Level with one client, 4 to 19 % more at four and eight in both orders; output checks in the evidence. In production by the owner's approval (#4033) |
| nemochonk-tp3-xtx | Serial MTP, three, adaptive window | Decided 22 December |
| qwen27b-tp3-long-q8 | DFlash2, seven alone and three from two | Measurements of December (ENG18); no new run, no signal for one |
| qwen4-tp2-xtx-iq8r | DFlash2, three | Four did not fit; no alternative was measured at 1, 4 and 8 clients, no signal for one |

The last two rows are recorded choices without a comparison on the current release. Drafting the next step during verification (GLM13) closes with its bound of about 13 %: the drafter needs states that exist only after verification. Look at it again if upstream hands them over early. The slow first rounds of the load rule after a start go to [ENG23](../../active/tuning-radiance-engine/ENG23.md).

## Taken over on 28 December 2026: drafting the next step during verification (GLM13)

- **Idea:** on two-card Glimmer the idle R9700 drafts the next block while the XTX cards still verify this one.
- **Known:** with perfect overlap the gain is 12.6, 13.1 and 12.9 % at one, four and eight clients. All seven drafts are accepted in 50 to 53 % of the blocks, and one of the three most common lengths fits in 79 to 83 %. The drafter needs five inner states of the model for each accepted token, and those do not exist before verification ends. So nothing can be built today.
- **Left:** traces that keep the order of draft, correction and accepted tokens, then an exact replay. Guessed state is never written to the cache, and a stale draft is dropped on cancel, slot reuse or a change of width.
- **Gates:** the same output distribution, no loss of acceptance that eats the gain, one and eight clients not slower.
- **Resume:** this item's screens record such traces for Glimmer, or upstream hands over the states early. This does not hold up the closing of the rest: if only this part is left, close with the bound as the answer and note it for the next upstream bump.

## Change Log

- 2026-12-22T14:37:54.132438+00:00 (created-by): Created by bigcherry-1
- 2026-12-22T14:38:15.347953+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-22T18:28:28.012683+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.358950+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.395492+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:12.914026+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.585013+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:53:47.969682+00:00 (updated-by): Updated: order=9
- 2026-12-28T12:59:09.217894+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:notes
- 2026-12-28T13:03:15.723026+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples
- 2026-12-28T14:10:39.950408+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution
- 2026-12-28T14:12:24.952231+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T14:14:43.462509+00:00 (updated-by): Updated: section:detailed_solution

## Reviews

- RV9879
- RV9880
- RV9883
- 2026-12-28T15:40:49.671641+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T15:51:17.230943+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T15:54:27.164196+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T16:51:57.259174+00:00 (updated-by): Updated: section:description, section:detailed_solution
- 2026-12-28T17:04:39.122531+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T17:11:22.876067+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T17:24:54.086790+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T17:25:40.886679+00:00 (updated-by): Updated: section:detailed_solution
- RV9884
- 2026-12-28T18:32:21.863965+00:00 (updated-by): Updated: section:detailed_solution
- RV9885
- 2026-12-28T20:13:21.116649+00:00 (updated-by): Updated: section:detailed_solution
- RV9886
- 2026-12-28T21:23:50.642544+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T23:39:59.996480+00:00 (updated-by): Updated: section:notes
- 2026-12-28T23:40:34.797586+00:00 (state-transition): State: pending → completed
