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

# The longest session that keeps every expert on the cards

## Description

Owner, 2026-12-23: sessions as long as possible, with the experts still in VRAM. Two layouts keep a stated length today because a longer one would move experts to host memory: qwen4-tp2-xtx-iq8r (262,144) and qwen4-r9700-iq4r (393,216). This item makes room for longer sessions and lets the engine find the longest one. RSC47 holds the rule and the measurements.

## Steps

1. [x] Measure what a smaller score table saves (A0): passed, 906 MiB against 2.63 GiB at 256 rows (bigcherry-4).
2. [ ] Smaller score table: one radiance patch on qwen4exp (A).
3. [ ] Experts-first length: radiance patch and bc-serve (B). Separate PR.
4. [ ] Remove `max-model-len` from the two configs, card checks, tables (C).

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

Estimate, not tested:

| Rows W | iq8r longest | r9700 longest |
|---:|---:|---:|
| 2,048, today | about 440,000 | about 925,000 |
| 512 | about 715,000 | 1,048,576, with about 0.2 GiB spare |
| 256 | about 760,000 | 1,048,576, with about 0.4 GiB spare |

These assume the serving start keeps the work buffer sized for 1,048,576 (see B, "Left out").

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

Result, 2026-12-23: 906.06 MiB at 256 rows on build 479447, one measuring start. It agrees with the 256-row estimate in the table above, which assumed 0.88 GiB. 512 rows was not measured.

**A1, correctness.**
- CPU test on the reference rows: a 600-row step of 2 decode sequences and 3 prefill sequences, lengths not multiples of 4 or W, one ending exactly on a window. Windowed and whole runs give the same `sel`, `nsel` and `sequ`, byte for byte. Also one sequence of 2,048 rows, and T = W and W + 1.
- The test must fail when `nc` or the block table is taken from sequence 0.
- Card, both Qwen4 layouts and flashnext-4gpu: the same 32-token greedy replies as main at 8K, 32K and 200K prompts, one request at a time, and a score run on a recorded reference equal to main's.
- Card, four prompts at once: every reply finishes and the keys are found. Token equality is not required there, as batching differs from run to run.

**A2, speed.** main, W = 512, W = 256, W = 256, W = 512, main on qwen4-tp2-xtx-iq8r: one 32K prompt and four 8K prompts, first-token time. Ship 256 if it is within 1 % of main, otherwise 512. **Stop and report** if 512 is more than 1 % slower. Then repeat main against the chosen W on flashnext-4gpu, which uses the same code.

### B. The longest session that keeps the experts

Why experts move today: the engine reserves cache for one session of the maximum length (`VramFacts::kv_one`) and the experts get what is left, both in `vram_budget_resolve` and in `refit_serving_pools`. The host pool that bc-serve derives afterwards then makes that split permanent. So the only thing to change is that reservation.

It applies when no length is stated, no `kv-cache-tokens` is stated, the model has routed experts, the cache lends on every rank, and there is no fleet claim. Everything else behaves as now.

In `Engine::plan`, after table placement is settled and before `vram_budget_resolve`:

    # context_limit.h, pure arithmetic with its own test
    experts_first(cfg, facts, probes, wanted, sealed):
        try_facts = facts with, on each rank, expert_floor = experts and kv_one = kv(QUANTUM)
        if vram_budget_trial(cfg, try_facts, &tb) fails or tb.experts < tb.expert_ceiling:
            return none                          # they cannot all fit at any length
        room = tb.elastic - tb.expert_ceiling - 2 MiB
        L = min over ranks of probe.paged_tokens(room), down to a multiple of QUANTUM (4,096)
        L = min(L, wanted)
        if sealed:                               # serving start
            refuse if sealed > L, naming both    # less room than when it was measured
            L = sealed
        return L

    L = experts_first(...)
    if L:
        for each rank: facts.expert_floor = facts.experts;  facts.kv_one = kv(L)
        kv_floor = max of the ranks' kv_one      # what bc_plan_memory_note receives
        log "context limit: experts first, L of WANTED tokens"
    else:
        log that the experts do not all fit, and keep today's split
    ...
    at the RSC42 block: served = L, why "experts", when L is set

    kv(n) = probe.pool_mib_for_tokens(n) in bytes, at least the fixed state rounded up, as kv_one is computed now

The cache still takes everything the experts leave, so its total is L or a little more, shared by all sessions.

Points to get right:

- **The 2 MiB.** `measurement_pool` reserves one MiB for rounding and raises the host pool when the floor does not fit. Without the margin it would lower the floor and move experts again.
- **The serving start must use the measured length.** `check_engine_plan` compares one session's cache bytes exactly. Free VRAM can differ by a few MiB between the two starts, so deriving twice can give two lengths and a refused start. bc-serve therefore passes the sealed length: a new optional `EngineAdmission::derived_context_tokens`, written when the length's origin is "derived" and absent in a measuring start. It is not `--max-model-len`, which would change the plan.
- `kv_one_session.bytes` in the plan is now for L, and `host_kv_bytes_per_token` divides it by the served length. Check that both use L.
- bc-serve then finds every expert resident and derives a host pool of 0. No rule changes there.
- Plans stored by older builds must be measured again: the plan key has to change with this patch.
- With an expert helper the experts need not all fit on the engine's cards, so this rule returns nothing and today's split stands: the full session is reserved and the helper takes the experts that are left. That is right as long as the helper has room. If it has not, experts go to host memory, so such a layout states a length that avoids it.
- The kv ceiling stays sessions x the wanted length, so the plan's ceiling is the same in both starts.

Tests: everything fits at the maximum; the length is cut; the experts cannot fit (today's split, byte for byte); uneven ranks take the least; `sealed` equal, below and above the room; stated length and stated `kv-cache-tokens` unchanged; `measurement_pool` leaves the result alone; the admission field round-trips and an older document without it still reads.

**B0, the smallest test that can disprove this.** The arithmetic test fed with the recorded iq8r and r9700 numbers in the table above must give the estimates. Then one measuring start on qwen4-tp2-xtx-iq8r must report 15.34 GiB of experts and a host pool of 0. **Stop** if bc-serve's second measurement changes the length or the pool.

**Left out.** The serving start could declare its buffers at L instead of the maximum, which would give iq8r perhaps 10,000 to 40,000 tokens more. It changes the plan comparison, so it is not worth it unless the owner asks.

### C. Configs and card checks

After A and B are merged: remove `max-model-len` from the two Qwen4 configs, then for each one start, one prompt at 97 % of the length with five planted keys, and the split from the log. Also start flashnext-4gpu, qwen4-tp2-xtx-iq4r and nemochonk-tp3-xtx once: length and resident experts must be as before.

qwen4-tp2-xtx-iq4r and nemochonk-tp3-xtx may then drop `kv-cache-tokens`, as the experts keep their place without it. That is a separate change with its own measurement.

## Dependencies

- RSC47 (PR 3563) merges first; it can merge without this.
- The other Flash-Next layouts keep their files and stated lengths; only flashnext-4gpu gets further context work (owner, 2026-12-23).

## Validation

- A0, A1, A2, B0 and the card checks in C, each recorded with its numbers in docs/evidence.
- Radiance patches apply on the pinned release, and the component and tools tests pass.

## Acceptance Criteria

- qwen4-tp2-xtx-iq8r and qwen4-r9700-iq4r state no length, keep every expert on the cards (15.34 and 15.21 GiB), and serve the longest session the engine derives.
- Each finds five of five keys at 97 % of that length.
- Replies one at a time are identical to main's, and prefill is at most 1 % slower.
- No other config changes its length or its resident experts.
