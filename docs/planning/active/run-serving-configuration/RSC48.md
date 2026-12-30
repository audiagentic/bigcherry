---
id: RSC48
order: 13
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T09:55:30+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P2
---

# Sparse attention with less memory: a smaller score table, and 8-bit block keys

## Description

**Queued, 29 December 2026.** Next: build the patch of the score table and run its card check. The notes say how to pick up the parked branch.

Since 28 December 2026 this item also holds, at the end of the notes: 8-bit block keys.

Owner, 2026-12-23 (second decision): every layout serves 8 sessions, each up to the model's maximum, extended length included, over one shared cache. The cache need not hold more than one full session. A session is never shortened to keep experts on the cards. This replaces the earlier rule of the same day, "experts before context".

At the maximum length the sparse-attention score table alone takes 2 GiB a card on Qwen4. This item shrinks it, so that fewer experts have to leave the cards. RSC47 holds the rule and the configs.

## Steps

1. [x] Measure what a smaller score table saves (A0): passed, 906 MiB against 2.63 GiB at 256 rows (bigcherry-4).
2. [ ] One radiance patch, `rad0141_qsa_score_windows` (check the number is still free). Without cards: code, host tests, build. bigcherry-2.
3. [ ] Card checks: memory, same output, speed, then the maximum length. One lease. bigcherry-4 runs, bigcherry-2 prepares the script.

Design: bigcherry-3. Design and code review: codex-rum64-212, then bigcherry-3 for the code.

Dropped: deriving a shorter session that keeps every expert on the cards. It is against the owner's second decision.

## Detailed Solution & Technical Design

Checked against the composed 2.13.0 source on 2026-12-25. Files: `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/qwen4exp_fp8/rad_qsa.h`, `docs/QSA.md`, `tests/arch_test.cpp`. No ABI field, no scheduler change, no kernel change. Qwen4 and Flash-Next share this code.

### What the table costs

`qsa_score` has one row for each token of a step and one column for each block of 4 tokens: `max_tok x max_ctx / 4` floats. That is 2 GiB a card at 2,048 rows and 1,048,576 tokens. It sits in the work buffer (activation arena). With W rows it costs W bytes for each token of length, 256 MiB at W = 256.

### What it gives, and what it does not

qwen4-tp2-xtx-iq8r, one card, no cache memory on loan. An expert takes 3.07 MiB. "Today" is recorded, "after" is arithmetic and must be measured.

| Expert places | Today | After |
|---|---:|---:|
| Permanent | 3,877 | about 4,459 (+582 from 1,787 MiB) |
| Borrowed from the work buffer during replies | 748 (less 0-160 swap allowance) | about 166 |
| Total during replies | about 4,625 | about 4,625 |
| Total during a 2,048-row prompt step (nothing borrowed) | 3,877 | about 4,459 |
| Missing of 5,120 during replies | 527-687 | about the same |
| Missing of 5,120 during prompts | 1,275 | about 693 |

- **The 527-687 missing experts are the figure before this patch, and it hardly moves.** While replies run, the work buffer is already lent to experts. The table's memory is therefore not new to them. The earlier note that the patch closes this gap was wrong.
- **Prompts gain.** A wide prompt step uses the whole work buffer and can lend nothing. About 46% fewer experts have to be copied in each step.
- Expect no change in decode speed. A loss there means the smaller loan costs more than the permanent places give, and the patch does not ship.

### Design

A step wider than the table is scored in windows of W rows. The code already does this for a step of one sequence under `prefill-span`. Missing is a step of several sequences.

1. **Table rows.** `W = max(256, decode rows)`. Decode rows are `max_seqs * (1 + max_spec)` rounded up to 4, so replies and verification always fit in one launch as today.
2. **Windows never cross sequences.** The decode sequences at the front of a mixed step are one launch. Each prompt sequence is cut on its own. The bounds come from `RadBatch::cu_seqlens_h` (rad0025).
3. **Window bounds on the card.** A window needs `{0, n}`. One constant table holds the pair for every n up to W, 2 KiB. A new transient buffer `qsa_cu` is filled by one copy from pinned memory at the start of each step that needs windows. The bytes never depend on the step, so a recorded pass can replay the copy.
4. **The buffer is a transient, not persistent.** Upstream measured that a persistent buffer shifts every activation by 256 bytes, which made the expert gather on Flash-Next 73% slower. An undeclared use makes the planner keep it for the whole step, which is what we need.
5. **Declare `qsa_cu` at every size of the work buffer**, also where the step fits in one launch, so that all declares hold the same list of buffers.
6. **Leave `pipe_bounds` and `pipe_cu` alone.** The delta net and the pipelined step read them.
7. **Recorded passes.** The core puts the sequence bounds in the key only for prompt and mixed steps. The drafter's history pass is marked as decode and can hold several sequences and more than W rows. Two such passes with equal totals and different bounds would share a recording, and the second would score with the first one's windows. So `pass_key` in `qwen4exp_fp8.cpp` returns 0 (do not record) for a decode-phase pass with several sequences and more than W rows.

Points to get right:

- Windows go in rising row order. A kernel works on tiles of 4 or 16 rows; the host test checks that no row outside the window changes.
- The two block tables have their own row widths: `bkb->block_table_pitch` and `atb->block_table_pitch`. Each is offset by its own.
- `nc` is one entry for each sequence: offset by s, not by row.
- The column bound of a window counts from the start of its sequence, not of the step.
- The history pass has `n_seq_decode` 0, so every sequence is cut on its own. That is correct.
- The refusal above 512 Mi elements and its message use the new row count.
- `docs/QSA.md`, "The score plane is the one buffer", describes the new rule.

Replies must be byte-identical. Each query row reads only its own query, position and page list.

## Code Samples & Guidance

```cpp
// qwen4exp_fp8.cpp, declare, in place of the qsa_rows rule
constexpr int64_t kQsaWindow = 256;                          // 512 if the speed check asks for it
const int64_t dec  = (g.max_seqs * (1 + g.max_spec) + 3) / 4 * 4;
const int64_t W    = std::max(kQsaWindow, dec);
const int64_t rows = std::min(W, g.max_tok);
m.qsacfg.plane_rows = rows < g.max_tok ? rows : 0;
m.b_qsa_cu = decl_b(b, nm.f("qsa_cu"), RAD_I32, {2 * rows}); // transient, at every arena level
m.qsaw.score = decl_b(b, nm.f("qsa_score"), RAD_F32, {rows, m.qsacfg.max_blocks});

// once a step, before any layer; also before m.mtp.step
static const int32_t* qsa_bounds(RadCtx* c, const RadBatch* batch, Model& m) {
    const int64_t PR = m.qsacfg.plane_rows;
    if (!PR || batch->n_tok <= PR) return nullptr;           // one launch: the step's own cu
    // m.qsa_cu_h, pinned, filled once and freed like pipe_cu_h: pair r = {0, r ? r : PR}
    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_qsa_cu);
    if (!m.qsa_cu_h || !d ||
        rad_memcpy_async(d, m.qsa_cu_h, 2 * PR * sizeof(int32_t), rad_stream(c)) != RAD_OK)
        return nullptr;                                      // step() then fails the step
    return d;
}
// step_serial, step_pipelined and Mtp::qsa_win_cu hand this to QsaIndexer::step;
// the delta net keeps pcu from pipe_bounds.

// pass_key, before `if (batch->phase == RAD_PHASE_DECODE) return 1 | sel;`
if (batch->phase == RAD_PHASE_DECODE && batch->n_seq > 1 &&
    m.qsacfg.plane_rows > 0 && batch->n_tok > m.qsacfg.plane_rows) return 0;

// rad_qsa.h, QsaIndexer::step, in place of the `T > PR` branch
if (T > PR) {
    const int32_t* h = batch->cu_seqlens_h;
    if (!win_cu || (S > 1 && !h)) { rad_step_fail(c_, "qsa: ..."); return; }
    // seq0, nseq: the sequences of the launch; r0, n: its rows; past: rows of the sequence up to its end
    auto issue = [&](int64_t seq0, int64_t nseq, const int32_t* cu, int64_t r0, int64_t n, int64_t past) {
        int64_t lw = (batch->max_ctx_len + past + batch->n_spec + c.ratio) / c.ratio + 1;
        lw = std::max<int64_t>(1, std::min(lw, live));
        const int32_t* bk = bkb->block_table + seq0 * bkb->block_table_pitch;
        const int32_t* at = atb->block_table + seq0 * atb->block_table_pitch;
        score (q rows r0..r0+n, bk[nseq], cu[nseq + 1], nc rows seq0..+nseq, positions + r0)
              -> score rows 0..n, lw columns
        select(score rows 0..n, at[nseq], nc rows seq0..+nseq, positions + r0, cu[nseq + 1])
              -> sel, nsel, sequ rows r0..r0+n
    };
    const int64_t DS = batch->n_seq_decode, DT = batch->n_tok_decode;
    if (DT > PR) { rad_step_fail(c_, "qsa: decode rows exceed the score table"); return; }
    if (DT > 0) issue(0, DS, batch->cu_seqlens, 0, DT, DT);
    for (int64_t s = DT > 0 ? DS : 0; s < S; ++s) {
        const int64_t a = S == 1 ? 0 : h[s], e = S == 1 ? T : h[s + 1];
        for (int64_t w = a; w < e; w += PR) {
            const int64_t n = std::min(PR, e - w);
            issue(s, 1, win_cu + 2 * (n % PR), w, n, w - a + n);
        }
    }
    return;
}
```

Host test: record the issues of `step()` with the existing `kit` of `arch_test.cpp`, then run each score and select issue through `ref_qsa_score` and `ref_qsa_select` on real host arrays. Do the same with `plane_rows` 0 and compare.

## Files

- New: `engines/radiance/patches/rad0141_qsa_score_windows/` (`patch.py`, `patch.toml`, README, SUMMARY), with its line in `config/recipes.toml` after rad0136
- Edited by the patch: `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/qwen4exp_fp8/rad_qsa.h`, `arch/qwen4exp_fp8/rad_block_mtp_hc.h` (comment only), `docs/QSA.md`, `tests/arch_test.cpp`
- Order: after rad0025 and rad0026 (`cu_seqlens_h` and its key). State both in `requires`
- `docs/evidence/<date>-rsc48-score-table/README.md` after the card run

## Validation

**Without cards.** Every case compares windows with one whole launch: `sel`, `nsel` and `sequ` equal byte for byte. Guard values behind the last row of each output and behind row W of the score table stay untouched.

1. One sequence of 2,048 rows; T = W and T = W + 1.
2. Mixed: 2 decode sequences of 4 rows, then a first prompt of 3 rows, then one ending exactly on a window, then one of W + 5 rows. Lengths not multiples of 4.
3. The two block tables have different row widths.
4. Second window of a sequence that already has cached blocks (nonzero start), above the 2,051-token bound, so that the choice depends on scores.
5. History pass: decode phase, 3 sequences, more than W rows, `n_seq_decode` 0.
6. `pass_key`: two history passes with equal totals and different bounds are not recorded. A plain decode and a verify step keep today's key.
7. A replayed prompt pass issues the same copy and windows.
8. Existing `qsa_*` tests pass. `qsa_a_widened_step_resolves_the_launch_that_reads_each_window` takes its window count from `plane_rows`.
9. All arena levels declare the same buffers.

Each must fail once on purpose: `nc` from sequence 0, a block table offset by the other table's width, the column bound counted from the step.

**On cards**, one lease, main and patch from the same base. Start with memory; stop there if it fails.

1. Memory, one start each on qwen4-tp2-xtx-iq8r: for each card the work buffer, permanent expert places, places borrowed during replies, missing experts at 256 rows and at 2,048 rows, cache tokens. Expected work buffer 0.9 to 1.2 GiB. **Stop** above 1.6 GiB.
2. Same output: 32-token greedy replies at 8K, 32K and 200K prompts, one at a time, on both production layouts that use the code (qwen4-tp2-xtx-iq8r, flashnext-4gpu) and qwen4-r9700-iq4r. Four prompts at once: every reply finishes and finds its key.
3. Prompt with a full cache: 34,814 tokens while other sessions hold about 70% of the cache. Record the share held, experts copied by the stager for each step and card, and the time. Main, patch, patch, main.
4. Speed: main, 512, 256, 256, 512, main. Cold 32K prompt, four 8K prompts, decode at 1, 4 and 8 clients. Then main against the chosen size on flashnext-4gpu.
5. Maximum length: one prompt at 97% of the length with five planted keys, on both Qwen4 layouts.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] All host cases pass, each deliberate fault is caught, and the patch applies on the pinned release.
- [ ] Output is identical to main's, one request at a time.
- [ ] Permanent expert places rise by at least 500 a card on qwen4-tp2-xtx-iq8r, and the stager copies at least that many fewer in a 2,048-row step at a full cache.
- [ ] The 34,814-token prompt at about 70% held cache gets at least 1.0 s of its 2.7 s loss back. Arithmetic says about 1.2 s.
- [ ] Decode at 1, 4 and 8 clients is not slower outside the spread of two main runs, on Qwen4 and Flash-Next.
- [ ] A cold 32K prompt is at most 1% slower. 256 rows ships if it meets this, otherwise 512; if neither does, stop and report.
- [ ] Five of five keys at 97% of the length. No layout serves a shorter session.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../completed/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

2026-12-25. One remaining step: build the patch of part A and run its card check; bigcherry-2 after RSC60 PR 2 (proposed, the lead assigns). It has gained weight: with a full cache qwen4-tp2-xtx-iq8r lacks room for 527 to 687 experts a card, and prompts read about 30 % more slowly when other sessions hold two thirds of the cache (6.27 against 8.99 s for 34,814 tokens). This patch frees about 1.8 GiB a card, about 600 experts, and needs no helper card.

2026-12-25, from codex's study of long prompts on a full cache (qwen4-tp2-xtx-iq8r). The engine copies the experts that have no place on the card again in every prompt step, used or not, about 160 ms a step. So the loss follows the number of missing experts times the number of steps, and this patch lowers the first. Add to the card check: the 34,814-token prompt with the cache about 70 % held by other sessions, before and after; the prompt stager's counters show the experts copied. Goal: at least 1.3 of the 2.7 s back, decode not slower. The other ways are closed: a helper for prompts only is not supported by the code and would send 8.6 GB over the slow link for this prompt; a step of 4,096 rows saves an estimated 1.28 s and 8,192 rows need more working memory, most of it for this same table. With the smaller table, larger steps can be looked at again, only if this patch misses the goal.

2026-12-25, design brought to 2.13.0 with codex's review points. Two corrections to the notes above. The patch does not close the 527-687 experts missing during replies, because that memory is already on loan then; it helps prompts. The goal for the full-cache prompt is 1.0 s instead of 1.3 s: 582 of 1,275 missing experts is 46%, and 46% of 2.7 s is 1.2 s.

2026-12-26. The owner's new order replaces the decision of 23 December: all experts are loaded first, the cache takes the rest, and one session is the smaller of the model's maximum and the cache (RSC53). The purpose of this patch changes with it: with all experts resident no expert is missing, and the memory it frees goes to the cache and to a longer session. On qwen4-tp2-xtx-iq8r the cache falls by about 0.41 tokens for each token of session length; with 256 table rows most of that goes away. Estimate: one session of about 750,000 tokens instead of 524,288. In the card check, the counts of experts and the 34,814-token prompt are replaced by: cache tokens and longest session with all experts resident, at the same speed. Memory first, as before.

2026-12-27, deferred as speed work, by the owner's order: management, deployment and clean-up first.

## Taken over on 28 December 2026: 8-bit block keys (ENG07)

Same attention code, same aim: more room on the cards. It does not hold up the score table.

- **Left:** [the design](../../../evidence/2026-11-20-eng07-qsa-design/README.md) is done: signed 8-bit keys with one 16-bit scale for each 32 values. First the share of selected blocks that change against 16-bit keys, at 48K, 100K and 248K, before any serving run. Then KL no worse than 0.00269, 18 of 18 needles at 48K and 100K, decode and first token level on `flashnext-4gpu`, and capacity from the engine log. It ships as an opt-in row or is rejected with the numbers.
- **Known:** 192 MiB become about 102 to 108 MiB for one session of 262,144 tokens, a few percent of the cache. It does not close the 5.47 GB that eight sessions lack. The danger is a wrong block chosen, not a noisy value, so KL alone is not enough. Also check return of a rejected draft, restore, and shared prefixes.
- **Resume:** Flash-Next meets a real capacity limit.

## Dependencies

- None for A. The configs with 8 sessions and full length are bigcherry-4's change under RSC47.

**Parked, 27 December (branch limit).** #3799 is closed without merging; its last commit is `13de02dc8` (GitHub keeps it: `git fetch origin refs/pull/3799/head`). It conflicts with main and waits for a card check. All experts are resident since RSC53, so it no longer speeds prompts up; it frees memory for the cache and longer sessions. To resume: take the patch onto a new branch from main, check that rad0141 is still free, build, then the card check above.

## Change Log

- 2026-12-25T10:19:11.180300+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:20:35.529945+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:10:38.930078+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-25T11:10:39.058285+00:00 (updated-by): Updated: section:notes
- 2026-12-25T18:52:41.405856+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:52.746079+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.244421+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.800632+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-28T11:53:48.756587+00:00 (updated-by): Updated: order=17
- 2026-12-28T23:40:36.175356+00:00 (updated-by): Updated: order=9
- 2026-12-29T10:24:21.452045+00:00 (updated-by): Updated: order=10
