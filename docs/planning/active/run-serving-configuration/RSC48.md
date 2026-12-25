---
id: RSC48
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T09:55:30+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P0
---

# A smaller score table, for more room at the maximum session length

## Description

Owner, 2026-12-23 (second decision): every layout serves 8 sessions, each up to the model's maximum, extended length included, over one shared cache. The cache need not hold more than one full session. A session is never shortened to keep experts on the cards. This replaces the earlier rule of the same day, "experts before context".

At the maximum length the sparse-attention score table alone takes 2 GiB a card on Qwen4. This item shrinks it, so that fewer experts have to leave the cards. RSC47 holds the rule and the configs.

## Steps

1. [x] Measure what a smaller score table saves (A0): passed, 906 MiB against 2.63 GiB at 256 rows (bigcherry-4).
2. [ ] Smaller score table: one radiance patch on qwen4exp (A).
3. [ ] Card checks and tables at the maximum length (C).

Dropped: deriving a shorter session that keeps every expert on the cards (the former part B). It is against the owner's second decision and was never built.

Implementer: bigcherry-4. Design and review: bigcherry-3.

## Detailed Solution & Technical Design

### What takes the room

Recorded starts, per card:

| | iq8r at 262,144 | iq8r at 1,048,576 | r9700 at 1,048,576 |
|---|---:|---:|---:|
| Work buffer (activation arena) | 970 MiB | 2.63 GiB | 2.76 GiB |
| Room for experts and cache | 19.66 GiB | 17.96 GiB | 25.11 GiB |
| All experts | 15.34 GiB | 15.34 GiB | 15.21 GiB |
| Cache for one full session | 1.6 GiB | 5.93 GiB | 11.22 GiB |

The work buffer grows with the maximum length because of the sparse-attention score table, `qsa_score`: `max_tok x max_ctx / 4` floats, 2 GiB at 2,048 rows and 1,048,576 tokens. With W rows it costs W bytes per token of length.

What the smaller table gives with one full 1,048,576-token session reserved, i8 cache. The "today" figures are recorded; the 256-row ones are the recorded room plus the saving, not a serving start:

| Experts on the cards | Today | 256 rows |
|---|---:|---:|
| qwen4-tp2-xtx-iq8r, a card, of 15.34 GiB | 11.86 GiB | about 13.7 GiB |
| qwen4-r9700-iq4r, of 15.21 GiB | 13.83 GiB | all, with about 0.4 GiB spare |

On qwen4-tp2-xtx-iq8r about 1.6 GiB of experts a card still do not fit. They go to host memory, or to the R9700 in the helper layouts.

### A. Smaller score table

Files: `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` (declaration, near `qsa_rows`) and `arch/qwen4exp_fp8/rad_qsa.h` (`QsaIndexer::step`).

`QsaIndexer::step` already scores a step wider than `plane_rows` in windows, but only a step of one sequence, and only with `prefill-span`. A step of several sequences is refused, because each window needs its own sequence bounds on the card. No new ABI field and no scheduler limit is needed:

- `RadBatch::cu_seqlens_h` (rad0025) gives the sequence bounds on the host, and the recorded-pass key already includes them for prefill and mixed steps.
- A window that lies inside one sequence needs only the bounds `{0, n}`. Those are constants. One table on the card, `{0, n}` for n = 1..W, 2 KiB at W = 256, is written once and never changes, so no step can overwrite what an earlier step still reads.

Declaration:

    decode_rows = align_up(max_seqs * (1 + max_spec), 4)
    W           = max(QSA_WINDOW, decode_rows)            # QSA_WINDOW 256 or 512, chosen by A2
    qsa_rows    = min(W, g.max_tok)                       # also in the smaller arena levels
    plane_rows  = qsa_rows < g.max_tok ? qsa_rows : 0
    # replaces the prefill-span rule; a span then uses W as well

Step, in place of the `T > PR` branch:

    if T <= PR: unchanged, one launch
    h = batch->cu_seqlens_h;  fail the step if null
    DS = batch->n_seq_decode;  DT = batch->n_tok_decode   # DT <= W by the declaration
    if DT > 0:
        issue(rows 0..DT, cu = cu_seqlens with DS + 1 entries, tables and nc of the first DS sequences)
    for s in DS .. S-1:
        for w0 = h[s]; w0 < h[s+1]; w0 += PR:
            wn = min(PR, h[s+1] - w0)
            issue(rows w0..w0+wn, cu = const_cu[wn],
                  block_table = table + s * pitch (1 row, both groups),
                  nc = nc[s] (1 entry), positions + w0, sel/nsel/sequ slices at w0)

    issue(rows, ...) = op_score into score rows 0..wn, then op_select from them
    live_w = min(live, (max_ctx_len + (w0 - h[s]) + wn + n_spec + ratio) / ratio + 1)

Points to get right:

- Ascending order matters. A kernel may write padding rows of its last tile (4 rows); the next window then overwrites them.
- Both block tables are offset by their own pitch, `bkb->block_table_pitch` and `atb->block_table_pitch`.
- `const_cu` lives outside the arena. The arena reuses its transients, as the comment at `pipe_bounds` says.
- Leave `pipe_bounds` alone: the delta net still reads it. `win_cu` is no longer needed by the indexer.
- The 512 Mi element refusal and its message must use the new row count.
- `docs/QSA.md` "The score plane is the one buffer..." must describe the new rule.

Results must be byte-identical. Every value a query row reads is its own (query, position, page list), and QSA.md already requires all forms of the selection kernel to write the same bytes.

**A0, the smallest test that can disprove this.** Before the step code: a lab build with only the declaration changed to W = 256. Run one measuring start (`--plan-memory`, no weights loaded) for qwen4-tp2-xtx-iq8r at 1,048,576 and read "activation arena". Expected 1.0 to 1.2 GiB against 2.63. **Stop** if it is above 1.6 GiB: another buffer then sets the peak, and we look at the buffer plan first. This start is not usable for serving.

Result, 2026-12-23: 906.06 MiB at 256 rows on build 479447, one measuring start. The saving is about 1.7 GiB a card. 512 rows was not measured.

**A1, correctness.**
- CPU test on the reference rows: a 600-row step of 2 decode sequences and 3 prefill sequences, lengths not multiples of 4 or W, one ending exactly on a window. Windowed and whole runs give the same `sel`, `nsel` and `sequ`, byte for byte. Also one sequence of 2,048 rows, and T = W and W + 1.
- The test must fail when `nc` or the block table is taken from sequence 0.
- Card, both Qwen4 layouts and flashnext-4gpu: the same 32-token greedy replies as main at 8K, 32K and 200K prompts, one request at a time, and a score run on a recorded reference equal to main's.
- Card, four prompts at once: every reply finishes and the keys are found. Token equality is not required there, as batching differs from run to run.

**A2, speed.** main, W = 512, W = 256, W = 256, W = 512, main on qwen4-tp2-xtx-iq8r: one 32K prompt and four 8K prompts, first-token time. Ship 256 if it is within 1 % of main, otherwise 512. **Stop and report** if 512 is more than 1 % slower. Then repeat main against the chosen W on flashnext-4gpu, which uses the same code.

### C. Card checks

After A is merged, on qwen4-tp2-xtx-iq8r and qwen4-r9700-iq4r with their shipped files (8 sessions, no stated length): one start each, the split from the log, and one prompt at 97 % of the length with five planted keys. Start flashnext-4gpu once as well, as it uses the same code. Record experts on the cards before and after.

With 8 sessions and three proposed tokens a decode step has 32 rows, well inside a 256-row window.

## Code Samples & Guidance



## Files



## Validation

- A0, A1, A2 and the card checks in C, each recorded with its numbers in docs/evidence.
- Radiance patches apply on the pinned release, and the component and tools tests pass.

## Effort & Risk



## Standards



## Acceptance Criteria

- Both Qwen4 layouts serve 1,048,576 tokens a session and hold more experts on the cards than before the patch: about 13.7 GiB a card and all 15.21 GiB.
- Each finds five of five keys at 97 % of that length.
- Replies one at a time are identical to main's, and prefill is at most 1 % slower.
- No config serves a shorter session or holds fewer experts than before the patch.

## Notes

2026-12-25. One remaining step: build the patch of part A and run its card check; bigcherry-2 after RSC60 PR 2 (proposed, the lead assigns). It has gained weight: with a full cache qwen4-tp2-xtx-iq8r lacks room for 527 to 687 experts a card, and prompts read about 30 % more slowly when other sessions hold two thirds of the cache (6.27 against 8.99 s for 34,814 tokens). This patch frees about 1.8 GiB a card, about 600 experts, and needs no helper card.

2026-12-25, from codex's study of long prompts on a full cache (qwen4-tp2-xtx-iq8r). The engine copies the experts that have no place on the card again in every prompt step, used or not, about 160 ms a step. So the loss follows the number of missing experts times the number of steps, and this patch lowers the first. Add to the card check: the 34,814-token prompt with the cache about 70 % held by other sessions, before and after; the prompt stager's counters show the experts copied. Goal: at least 1.3 of the 2.7 s back, decode not slower. The other ways are closed: a helper for prompts only is not supported by the code and would send 8.6 GB over the slow link for this prompt; a step of 4,096 rows saves an estimated 1.28 s and 8,192 rows need more working memory, most of it for this same table. With the smaller table, larger steps can be looked at again, only if this patch misses the goal.

## Dependencies

- None for A. The configs with 8 sessions and full length are bigcherry-4's change under RSC47.

## Change Log

- 2026-12-25T10:19:11.180300+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:20:35.529945+00:00 (updated-by): Updated: section:notes
