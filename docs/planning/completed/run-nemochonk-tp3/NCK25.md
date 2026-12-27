---
id: NCK25
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-23T19:51:48.739807+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# NemoChonk on a 16/8 cache: prove the kernels exact, then judge quality with a test that can decide

## Description

The owner wants NemoChonk on 16/8 (BF16 keys, INT8 values) and suspects the kernels, not the format. NCK04 rejected it on a mean KL of 0.0059 and 0.0065 against a BF16 cache. On this model any change in arithmetic gives 0.0047 to 0.0068 with a BF16 cache in both arms, so that test showed neither an accuracy loss nor sound kernels (docs/evidence/2026-12-24-nck25-kv-quality). This item reopens the work: first an exact kernel test, then the paired test against the native weights.

Design and review: bigcherry-3. Implementation: bigcherry-4.

## Steps

1. [x] Rebuild experiment nck04-sparse-i8 on the current pin and confirm which rows the graph names. No card.
2. [x] Test K: compare the packed GPU rows with the BF16 rows bit for bit, and with libref, over the case table.
3. [x] Test M: compare a 16/8 run with a BF16 run whose values were rounded the same way, on the whole model.
4. [x] Fix every mismatch and repeat 2 and 3 until both are exact.
5. [x] Check whether a scaling trial is needed. Defer test F because both quality intervals include zero on both sets.
6. [x] Test Q: paired quality against the native weights, on the 16 short documents and on long ones.
7. [x] Decide with the table. If needed, build the one scaling that test F ranks best and repeat 2, 3 and 6.
8. [x] One start of NemoChonk with 16/8: the packed rows issued, three facts found at 32K, known answers right, no fault.

## Detailed Solution & Technical Design

### What is known

| Part | State |
|---|---|
| Store (R9700, page 16) | shared row from rad0056, used by other models |
| Reader `mqa_attn_sparse_h256_b16i8` | rad0127, R9700 only, 16 query heads. Same body as the BF16 reader; only four value loads differ |
| Fault already found | the two loads for incomplete groups of four slots skipped the unpacking. Repaired; three facts then recovered at 32K, 262K and 1M |
| GPU reader against libref | no record of it |
| Token selection | a separate FP8 index. It does not depend on the cache format, except through the hidden states |
| Draft layer | keeps its own BF16 cache |

### Test K: exact kernel comparison

The packed reader turns codes and scales into BF16 values and then runs the BF16 body. So it must give the same bits as the BF16 reader on a page that already holds those rounded values. This needs no tolerance and separates a kernel fault from rounding.

```text
for each case:
    kv16  = random or captured K and V, BF16
    kv168 = GPU packed store(kv16)
    exp   = kv168 with every value replaced by bf16(code * scale), computed on the CPU
    A = GPU packed reader(q, kv168, slots)
    B = GPU BF16 reader  (q, exp,   slots)
    C = libref packed    (q, kv168, slots)
    D = GPU BF16 reader  (q, kv16,  slots)
    require  keys(kv168) == keys(kv16) bit for bit
    require  codes and scales(kv168) == libref store
    require  A == B bit for bit
    require  error(A, C) no larger than error(B, libref BF16 on exp)
    report   error(A, D)        # the format, not a fault
```

If A and B differ only by the compiler joining a multiply and an add, show it from the built code and use the reference bound instead. Do not loosen the test for any other reason.

| Path in the engine | Cases |
|---|---|
| Prefill, 2,048 tokens or fewer in the cache (all are taken) | M 1, 2, 65, 1,024, 2,048; lengths 1, 3, 4, 5, 15, 16, 17, 2,047, 2,048 |
| Prefill beyond 2,048 | selected slots from the engine's own selection, sorted and with gaps |
| Prefill of the last row only (`step_history_tail1`) | M 1 after a long store |
| Decode, several sessions | M 1, 4, 8 with different lengths in a batch |
| Draft verification | M 4, 8, 16, 32: up to eight sessions with three drafts |
| Verification after a rejected draft | store, reject, overwrite the same slots, read again |

For each path also run: contiguous and paged tables, page order reversed, a reused page with old content, a last page with 1 to 15 tokens, and slot -1 at each of the four positions of a group and in every combination (16 masks). Data: random, one large value among small ones, all zero in one group, and subnormal scales. The four load sites are two full and two masked; a counter in the test must show that each was reached.

Add the chained and unchained launch and the variant that fuses the output quantiser, if the graph uses it. A mutation check must fail the test: use the wrong scale group, skip the unpacking at each of the four sites in turn.

### Test M: the same idea on the whole model

Kernel tests cannot see a wrong page address, a stale page or a wrong stride in the engine. Add a diagnostic patch: with a BF16 cache, round V through the packed codes and scales before the store and write the result as BF16. Then run both arms:

- arm P: 16/8 cache
- arm R: BF16 cache with rounded values

With one session the engine repeats exactly since the NCK13 fix, so logits and tokens must be identical. Run the four-document recording, greedy decode of 512 tokens with and without drafting, a prefix resume, and a 32K prompt. Run each arm twice first; if an arm does not repeat itself, stop and find that cause. With eight sessions batch order may change the arithmetic, so compare there only if the BF16 control repeats.

Identical means the cache path has no fault, and everything left is rounding. The first differing layer and row locate a fault.

### Test F: size of the rounding

Capture q, V, scores and selected slots for each of the nine cached layers (eight of the main model plus the draft layer, which stays BF16 and serves as control) on six held-out documents. On the CPU compute the change of the attention output for:

| Scaling | Bytes a token and layer | Against 784 |
|---|---:|---:|
| One scale for 32 values, from the largest (now) | 784 | |
| One scale for 32 values, chosen for least squared error | 784 | same |
| One scale for 16 values | 800 | +2% |
| One scale for 8 values | 832 | +6% |
| BF16 | 1,024 | +31% |

Report the relative error per layer and per head beside the BF16 reader's own error against a double-precision result. The second row needs a new store only and no new reader. Groups of 16 and 8 fit the reader without a change of its load width, because a lane reads eight consecutive values.

### Test Q: quality

Use the accepted NCK07 method, not the KL between the two caches. Three recordings on the current build in one lease: native weights on the R9700, IQ8R layout A with BF16, IQ8R layout A with 16/8. Score both layout A arms against native and compare them document by document with `nck13_paired.py`.

1. The 16 documents, 4,202 positions, as before.
2. New: at least eight documents of 16K to 32K tokens, scoring the last 512 positions of each (`score_from`). The old documents are shorter than the 2,048-token selection, so they never tested it. Take them from public sources, not used for calibration.

Keep the direct KL as a diagnostic only, and beside it the KL of a changed prefill step size with BF16 ([rule](../../active/run-nemochonk-tp3/README.md#decision-and-evidence)). Replaying routes (rad0044) is optional: it covers other model code today, and is worth porting only if test Q cannot decide.

### Decision

| K and M | Q against native | Then |
|---|---|---|
| any mismatch | not run | kernel or engine fault: fix it, repeat |
| exact | the 95% interval of (16/8 minus BF16) includes zero or is below it, on both sets | quality accepted; go to speed |
| exact | above zero | rounding: build the best scaling from test F, repeat K, M and Q |
| exact | above zero again | report the measured cost against 1.9 GiB at 1M tokens; the owner decides |

The old limits (0.003, 0.08, 97%) are not used: the shipped layout misses them too.

### Ideas from forks

Ideas only, in our own words. bigcherry-4 reads the ones marked open before step 7. No fork read so far has a 16/8 reader for this sparse attention.

| Fork branch | Finding | Use |
|---|---|---|
| vick2djax fix-mqa-h8-wmma-sink | the compiler may move a matrix instruction under a condition and switch off half the wave, in the 8-head form of this kernel | already in our pin. Applies to the 8-head form a TP2 layout would use; check the built code of ours |
| keptn42 libgeneric-kv-store-i8-rope-chain | a store row announced chaining but launched unchained in one form | check that our packed store and reader honour chaining; covered by test K |
| HumbleTurtle quant-act-i8-row | one scale a head instead of one a row for a differently shaped input | not our case; the scale layout check in test K would catch the same kind |
| malic wpa8i8-slab-ahead | loads the next block's weights early, same bits, 4 to 9% faster | speed idea if unpacking costs time |
| xominous dflash2-h128-gqa3 | a drafter with its own INT8 or BF16 cache | none here |
| testeddoughnut libhalo-mistral-5-nano and -tuning | other card family; router and embedding attention | none here |
| jintakhan nemochonk-kv | streams BF16 and FP8 cache rows from host memory, with a card test of the store | test cases for paging |
| keptn42 mistrallarge5-fp8kv, hazyumps mistrallarge5, squarecylinder r3d-269-glimmer-rmsnorm-quant-i8, bakon sparse-sink-port | not fetched yet | open |

### TP2 layouts

A layout with attention on the XTX pair needs the 8-head reader on gfx1100, which rad0127 does not have. Build it only if NCK22 picks such a layout. Tests K and M then apply unchanged.

## Code Samples & Guidance



## Files

- engines/radiance/patches/rad0127_nck04_sparse_i8 (reader, reference, mistrallarge5 admission)
- a new diagnostic patch for test M, in the experiment only
- tools/tests/patch/test_nck06_tp3.py and a card test beside tools/lab/radiance/nck24_gate.cpp
- tools/lab/radiance/nck13_paired.py, nck13_corpus.py (long documents)
- engines/radiance/recipes.toml
- docs/evidence/2026-12-24-nck25-kv-quality and a results folder

## Validation

Smallest disproving test first. Steps 1 and the CPU part of 2 need no card. Test K needs the R9700 only (lease gpu2) for a few minutes. Test M and Q need all three engine cards for short runs. Build under the build lease, not while holding cards. Record build, pin, model hashes and input hashes with every result. Every mutation in test K must fail.

## Effort & Risk

Large. The likely outcomes are an exact result for the repaired reader, or a fault in a path nobody has compared yet. Risks: test M needs a repeatable engine, so it runs with one session; the interval on 16 documents is about 0.0005 wide on each side, so a smaller loss stays invisible and is reported that way; long recordings take about 0.5 MB a scored position.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- No model name or model constant outside the model plugin, no new setting
- No automatic merge of a kernel change before its card run
- Fork code is a source of ideas only

## Acceptance Criteria

- Tests K and M are exact, or each difference has a named cause and a fix.
- NemoChonk starts with `kv-cache-dtype: bf16_i8` on a normal build, with right answers and no fault.
- Report cache capacity and throughput for eight shared sessions and verify expert residency after a stored-plan restart.

## Notes

2026-12-24 (AEDT). Opened on the owner's direction. NCK04 stays closed as the record of the first attempt; its rejection of 16/8 no longer stands as a quality finding. The same weakness applies to its FP8 result, which is not reopened here because the owner wants 16/8.

2026-12-26. Owner, 26 December 2026: the work is about adding features, not about layouts. This item ends when the packed rows are exact and can be selected.

2026-12-27. The owner chose 214/214/84 with 16/8 and automatic sizing, accepting 7–10% slower decode for 2.5 times the shared cache. [NCK25 evidence](../../../evidence/2026-12-27-nck25/README.md) records 145 kernel passes, exact rounded controls, paired native-weight intervals including zero, cold retrieval and a saved-plan restart. Both starts held 2,665,024 tokens with all experts resident. At 164/164/184 keep the reservation until NCK27 proves the pool sizing.



**Closed, 27 December.** All eight steps are done and the acceptance criteria are met in the [evidence](../../../evidence/2026-12-27-nck25/README.md); #3908 is merged. Test F (other scalings) was not needed. No reading of the fork branches marked open under "Ideas from forks" is recorded; nothing here waits for them. For other splits the cache size follows from NCK27 part A (#3915).

## Change Log

- 2026-12-23T19:51:48.739807+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T07:30:36.582415+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-27T11:55:27.392280+00:00 (updated-by): Updated: section:notes
- 2026-12-27T11:55:31.602763+00:00 (state-transition): State: pending → completed
