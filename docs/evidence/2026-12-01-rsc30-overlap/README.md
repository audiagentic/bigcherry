# RSC30 slice 2: the overlap cache method

2026-12-01. Plan RSC30, design `docs/design/radiance-kv-cache-methods.md`. Patch `rad0082_kv_cache_method` in
`experiment.tier-offload`. `overlap` has run on cards for its cost to decode and prefill only, not for retention;
`copy-all` stays the default.

The designs tried before `overlap` (`bounded-writeback`, `owner`, `owner+stable`, `owner+gate`, `owner:1xres`) are on
branch `feat/rsc30-bounded-writeback`, head `f1b1479c9`, the record of those experiments with their remaining result
files. It is not merged.

## Carousel, no GPU (`carousel-grid.txt`, rows in `carousel-grid-rows.txt`)

`tests/carousel.cpp` at 1/16 of the production geometry (58,880 VRAM entries; host 131,072, 65,536 or 32,768; working
set 1.5x and 3x host plus VRAM; strict carousel, hot-set and zipf returns; one schedule seed), through the real tier
and prefix cache, prompts admitted a step at a time with a tier tick between. `lru` and `belady` are bounds with no
engine in the way. Reused tokens are prompt tokens of returning visits; a whole return reused the conversation's entire
previous history.

`overlap` runs at three overlap sizes, each an engine value: the scheduler's reserve (what the engine does), one prefill
step (8 entries here, 128 at production) and one tick's copy batch (16 here, 256 at production). The last two exist
only in the test program.

Sums over the 18 cells:

| Method (overlap size) | Reused tokens | Whole returns | Front entry clean / not | Room calls that waited |
|---|---|---|---|---|
| `copy-all` | 6,284,128 | 917 | - | 7 |
| `overlap` (reserve) | 8,318,160 | 1,065 | 109,389 / 343 (0.31% not) | 340 |
| `overlap` (step) | 8,372,672 | 1,050 | 109,517 / 591 (0.54% not) | 583 |
| `overlap` (batch) | 8,587,104 | 1,061 | 107,624 / 510 (0.47% not) | 512 |

- Every size reuses at least as many tokens as `copy-all` in all 18 cells.
- **Whole returns are fewer than `copy-all`'s in 6 cells** for at least one size. At the reserve size, in 4: host 131,072
  1.5x zipf 75 against 79 and 3x zipf 122 against 142; host 65,536 1.5x hot 59 against 62 and 3x zipf 65 against 68. The
  largest gap at any size is host 131,072 3x hot at the step size, 127 against 151 (155 at the reserve size).
- One cause, checked on three cells (host 131,072: 3x hot, 1.5x zipf, 3x zipf) with a temporary counter: none of
  `copy-all`'s partial returns is short by 8 entries (two turns) or less, while 17 of 70, 10 of 39 and 25 of 103 of
  `overlap`'s (reserve size) are. A conversation's newest turn has never been come back to; with the permanent part full
  it ties with an older entry that has not either, and on a tie the older one stays. Admission by reuse count so turns
  some whole returns into returns short by their last turns. It does not explain every partial return (42, 28 and 72
  of those missed over half the history). The admission rule is left as it is.
- Which size reuses most depends on the cell. With the two smaller hosts the smaller sizes reuse more on strict carousel,
  more than twice as much at host 32,768, and mostly on zipf. At host 131,072 the step size reuses less than the reserve
  in five of the six cells and the copy-batch size in three. The smaller sizes leave the entry next to go without a copy
  1.5 to 1.7 times as often, still under 0.6% of reclaims.
- The invariant checks found nothing broken, including prefix closure (no chain has a missing middle). In these grid runs
  they are **sampled**, about 40 times a cell, not run after every change; the recorded traces, run under `overlap`, check
  after each operation, and the contract cases at the points they name. Closure does not mean host memory holds every entry that left VRAM:
  admission by reuse count refuses some.

### Lazy release (`carousel-lazy-release-64-ticks.txt`, `carousel-lazy-release-1-tick.txt`)

The tables above are `overlap` before lazy release (d20028d87), when a resident entry gave up its host copy on every use
and a restore kept none. On cards (heavy agent replay, measured on that build) it copied 81.6 GB against `copy-all`'s
10.0 GB for the same reuse: each hit freed a copy, and every tier tick with a free slot copied the waiting entries from
the front again, with no limit to the overlap. Lazy release keeps such a copy as surplus, given back first when a copy
needs a slot (design, "Exclusive"). The carousel now takes a number of extra tier ticks after each request, standing for
its reply's decode steps (`production SCALE HOST WS PATTERN TICKS`). Each file compares every cell, the 18 above and 18
with a working set of 0.35x, 0.5x and 0.75x host plus VRAM (room to spare, as in the replay), at the reserve size:

| Cells, ticks after each request | Copies before / after (`copy-all`) | Reused tokens before / after | Whole returns before / after |
|---|---|---|---|
| grid, 64 | 1,296,645 / 1,225,385 (1,017,243) | 8,278,768 / 8,278,768 | 1,065 / 1,065 |
| roomy, 64 | 294,627 / 205,236 (187,899) | 3,500,160 / 3,500,160 | 594 / 594 |
| grid, none beyond its own | 1,163,492 / 1,084,576 (1,009,473) | 8,318,160 / 8,269,568 (-0.58%) | 1,065 / 1,063 |
| roomy, none beyond its own | 210,255 / 152,646 (167,964) | 3,436,176 / 3,494,640 (+1.7%) | 581 / 599 |

- **With 64 ticks, reused tokens and whole returns are the same as before in every one of the 36 cells.** Two cells
  have fewer whole returns than `copy-all` (host 131,072 1.5x hot and 3x zipf), exactly as before.
- **With no ticks beyond the request's own, the grid loses reuse:** 0.58% of reused tokens, 7 cells down and 3 up
  (-2.8% to +1.2% a cell), whole returns 1,065 to 1,063, and one more cell with fewer whole returns than `copy-all`
  (host 65,536 3x hot), five in all. Room calls that waited fell from 340 to 181, and host entries lost rose from
  101,943 to 103,550. Every real reply has decode steps, so the 64-tick result is the one this change is accepted on.
- The roomy cells reuse 1.7% more with no ticks (5 cells up, 2 down), and the 3 cells where `overlap` reused less than
  `copy-all` go to none.
- **The loss with no ticks belongs to that schedule** (`carousel-lazy-release-seeds.txt`; the carousel takes the
  schedule's seed). Over four seeds of the grid, lazy against the release-on-use behaviour, with no extra ticks: reused
  -0.58%, +0.16%, -0.03% and -0.17% (mean -0.16%), whole returns -2, -8, +3 and -6. With 64 ticks the two are identical
  on every seed. The release-on-use behaviour itself moves by -0.47% to +0.39% between no ticks and 64, by seed.
- Why a cleaner front can cost reuse, from counters added to a scratch build only: it sends about 0.8% more entries
  through admission (seed 0: 1,108,415 to 1,117,024 entries leaving VRAM). **Every host-only leaf admission compared
  against had a reuse count of 0**: the oldest leaf is a conversation's last turn that was never come back to, so
  reused-first admission works out as "anything used once displaces the oldest unvisited tail"; about 80% of the
  replacements were restored entries leaving VRAM again. Three other rules were tried and all reused less, with no
  ticks and with 64: ties to the entry leaving VRAM (-18%), never replacing (-22%), replacing only on a margin of two
  (-6.5%). The admission rule is left as it is.

### Surplus given up only for a copy the front needs (`carousel-surplus-on-demand.txt`)

On cards (reuse-pressure@2, a 60K-token pool, three rounds), `overlap` decoded 21.39-21.40 ms a step in the return
phase against 21.21-21.24 for VRAM only and `copy-all`. The tier's step-thread work is not the cause: on a decode step it
is microseconds, less than `copy-all`'s (cost bench, `steps` mode). The engine's own counters per phase tie decode time
to the bytes the tier moves while decoding: while priming, `copy-all` and `overlap` move the same 5.5-5.7 GiB to the host
and both decode 0.3 ms a step slower than VRAM only; in the return phase `overlap` moved 7.60 GiB to the host and 5.31
back, against 4.15 and 3.30 for `copy-all`. Part of `overlap`'s extra copying was surplus given up for copies the front
did not need, each one copied again when its entry next left VRAM.

A surplus copy now goes only for what the front lacks, to the demand or else the overlap, beyond the free slots. At the
reserve size, against lazy release as merged: copies fall 0.1% to 8.3% (64 ticks, roomy cells: 205,236 to 188,163, about
`copy-all`'s 187,899), reused tokens and whole returns are unchanged or up by one, and waits are unchanged or fewer. The
prefill-step overlap size, which exists only in this program, reuses 5.1% less at one tick on the grid.

### On cards after it, and copies paced beside decode-only steps (`carousel-copy-pacing.txt`)

With surplus given up only for needed copies (#2015, its lane), reuse-pressure@2 on the same arms, C D D C, all valid:
in the return phase `overlap` decoded 21.226-21.235 ms a step and `copy-all` 21.231-21.238 (VRAM only earlier
21.21-21.23), `overlap` moving 5.40-5.41 GiB to the host in that phase instead of 7.60; whole returns (39 and 26),
computed tokens and return p95 unchanged; no demand flush in any run. While priming, both methods still decode at
21.67-21.72 ms against VRAM only's 21.40-21.42, copying 5.5-5.7 GiB.

Copies beside a decode-only step are then held to what the front needs (design, "Copies beside decode"). In the
carousel, with 64 reply ticks after each request as decode-only steps: `overlap`'s reuse, whole returns, waits and
unclean fronts are unchanged and its copies 0.1% fewer; `copy-all` reuses 8.1% more on the grid and 9.0% more on the
roomy cells (whole returns 847 to 917 and 460 to 494) with fewer copies, the same as it does with no reply ticks: its
eager copies between turns had been filling the host with entries it then gave up. `copy-all` makes 7 room calls that
wait, all on the grid, as it does with no reply ticks.

**On cards** (`gpu-copy-pacing-qualifying.txt`; the rule keyed on what the next step carries, as reviewed): reuse-pressure@2,
order off, copy-all, overlap, overlap, copy-all, off, six valid runs. Reuse is unchanged (whole returns 3, 26 and 39 of
39), there was no demand flush, and `copy-all` issued no entry beside a decode step. While priming, `overlap` decoded
21.292 and 21.450 ms a step, **outside this run's off spread** (21.245-21.248) and below the earlier diagnostic run's
(21.461, 21.501). Priming runs fall in two modes by step mix, with total step time matching across arms within a mode;
**this run has no off run in the slower mode**, so parity there rests on an earlier build's off run. `overlap` had 1 and 3
decode steps over 30 ms while priming, off and `copy-all` none. Return decode: `overlap` +0.006 to +0.013 ms a step over
off.

### What c1871278c changed (`carousel-grid-c1871278c-change.txt`)

The first grid of this slice looked for the host's oldest leaf among only its 64 oldest entries, so a long run of
entries with children hid every victim: admission then skipped the comparison and a short front got no room. It also
kept the copy of an entry used while that copy was out. c1871278c fixed both and, in the same commit, aged and widened
the memory of removed keys. The file compares each cell before and after that **whole commit**; it does not separate
the changes, and its figures predate the reuse-count change below. `copy-all`'s retention figures are unchanged in every cell. The sums rose at all three sizes (reserve
+208,624 tokens), but not in every cell: reused tokens fell in 2 cells at the reserve size, 6 at the step size and 5 at
the copy-batch size. The largest change is host 131,072 1.5x strict carousel, 221,440 to 398,832 at the reserve size.

### What the reuse count counts (`carousel-reuse-count-variants.txt`)

A request counts a cached entry **once, when it adopts it**: at the admission's point of no return, so a hit that is
looked up and then refused or given back counts nothing. A removed key that is published again gains one. Neither
happens for what the request itself published before a preemption (`Request::cache_counted` keeps how far it has got).
Publishing an entry the index already has counts nothing.

Up to 95754d007 the count rose at publication instead, so a hit by a request that never published was missed, a
preempted request counted its own entries again, and identical requests running at once counted each other. The change
is **not a retention gain**: at the reserve size the carousel reuses 0.18% fewer tokens (whole returns 1,069 to 1,065;
7 cells down, 3 up), mixed at the other sizes. It is taken because the old count measured something other than reuse.
Counting adoption only, without the removed key's return, did worse (-1.1% at the reserve size) and would leave a
refused conversation unable to raise its count by coming back.

### Against the earlier experiment figures (`carousel-vs-experiment.txt`)

**`overlap` is not shown equal to `owner+stable`.** The experiment's figures were measured with an overlap sized by the
**prefill step**, not by the scheduler's reserve that `overlap` uses; it counted reuse at lookup, where `overlap` counts
adoptions; and its test program planned copies without asking whether any were waiting,
which the engine does ask. So the two are not a controlled comparison. Summed over the same cells it reused 8,695,280
tokens, against 8,318,160 for `overlap` at the reserve size (4.3% less) and 8,587,104 at the copy-batch size (1.2% less),
the gap at the reserve size split about evenly between the strict carousel and the hot and zipf cells. Single cells differ
by more in both directions (host 32,768 strict carousel at the reserve size: about half).

Those figures come from commit `9d5734441`, rebuilt here and matching exactly. The planning difference alone moves
`copy-all` on the host 32,768 1.5x carousel cell from 8,704 reused tokens to 224.

## copy-all = Radiance's RAM cache plus closure

`copy-all` is Radiance's own host KV tier with three changes from this plan: prefix closure (removing an entry for good
removes its subtree), drops settled after the reports and rebinds, and the dedup and lock fixes of slice 1. The trace
fixtures from before closure (`tests/golden-pre-closure`) hold the stock behaviour; the current tree no longer
reproduces them. Closure is the change that can alter what is hit: stock Radiance kept an evicted entry's descendants
indexed, unreachable until the missing entry was published again, and then reachable while they lasted.

Counted in a scratch build of the carousel under `copy-all`, over the 18 grid cells and the 18 roomy ones: the entries
closure removed only because an ancestor went, and every later lookup that reached such a key with its whole prefix
present, the one case where stock Radiance could have hit it (an upper bound: its LRU might have dropped the key
first).

| Ticks after each request | Descendants removed | Of them published again later | Lookups that missed one with its prefix present |
|---|---|---|---|
| none beyond its own | 6,405 (0.7% of 929,959 removals on the grid) | 3,119 | 0 |
| 64 | 41,156 | 24,328 | 0 |

Every key published again was published by a request that recomputed its chain from the missing entry on, which
stock Radiance would have recomputed too: its lookup stops at the first missing entry. In these schedules closure
cost no hit; it gave the room back sooner.

## Step-thread cost, no GPU (`cost-bench.txt`)

`tests/cost_bench.cpp`: about 860,000 indexed entries, host half that size, 400 ticks, two runs. Neither method removed
an entry. Measured at c1871278c, before the reuse-count change.

| Per call, median / p99 | `copy-all` | `overlap` |
|---|---|---|
| Tier tick (copy plan and landing, capacity pass, settle) | 137-139 / 173-177 us | 55 / 85-107 us |
| Scheduler's reserve trim, where it ran | p99 171 ms (**17** trims) | 92 / 114-145 us (**400** trims) |
| Room for 16 entries | 6 us / 169 ms | 16 / 29-42 us |
| Publication with its room | 111 us / 7.0-7.1 ms | 125-128 us / 5.0-5.4 ms |
| Release of a deep conversation (65,568 entries over 8) | median 5.9 ms | median 7.7 ms |

**The two trim rows are not like for like**: the pressure pattern makes `copy-all` trim 17 times and `overlap` 400 times,
so their p99s are over different events. `copy-all`'s milliseconds are its walk of every resident entry for copied ones;
`main` before prefix closure (`c67672b69`) measured about 160 ms median for it under an earlier form of this bench that
trimmed every tick. The index of host-only leaves costs `overlap` an allocation for each entry that leaves VRAM: with it
the release rose from about 6.3 to 7.7 ms and publication's median from about 108 to 126 us. That release is one call
under the scheduler lock, and larger subtrees take proportionally longer. The bench is a synthetic
pressure pattern, so these are costs of the code paths, not a prediction of step time on cards.

**Admission past protected leaves.** Each entry leaving VRAM for a full host walks past every older host-only leaf
that is protected (held by a waiting request, spared by a restore, a snapshot being saved) or has a job out. These
protections are checked before the tier's lock is taken. At 430,000 host-only leaves, per entry, median / p99: none
held 0.5 / 3.4 us, 64 held 0.7 / 9.1 us, 1,024 held 5 / 44 us, 16,384 held 254 / 737 us, all held 25 / 26 ms. A
chain has at most one leaf at its end, so the number skipped grows with the chains in use, not with the host's size;
the last row is not a state requests can produce at ordinary queue lengths. The cost is per entry leaving VRAM. No
further index is added.

**If allocation fails** while a removed subtree is being remembered, nothing is removed, but the memory of removed keys
may already hold some of them and have forgotten older ones. That changes later admission decisions only; it holds no
block or host slot.

## Cards: `overlap` against `off` and `copy-all`, cost only (`gpu-a-c1871278c.txt`)

Run on c1871278c, before the reuse-count change. These runs restored nothing; how the change affects cost on cards was
not measured.

Commit `c1871278c`, three cards (two gfx1100, one gfx1201), `qwen27b-tp3-long-q8` scaled to 1/8 (`max-model-len`
114,688, `gpu-headroom-mib` 10240), host tier 12,288 MiB, the arms differing only in the tier being off or its method.
`overlap` at the reserve size.

- Decode (8 streams for 180 s, one client sending new 8,000-token prompts), two passes in opposite orders. Neither
  method's median differs from `off` by more than `off`'s own two runs differ (0.24 ms). p99 means are about 0.65 ms
  above `off`'s for both, less than `off`'s own spread (0.74 ms).
- Prefill (that client alone for 120 s), order off, copy-all, overlap, overlap, copy-all, off. Median per-prompt rate:
  `copy-all` 1.3% and `overlap` 0.9% below `off`. By the engine's total time for the same 190 steps they are the same:
  +0.88% and +0.84%. So both cost about 1% of prefill; **these runs do not show one cheaper than the other**.
- `overlap` moved 12.9 GB to the host against `copy-all`'s 14.4 GB in the prefill runs, with no host drops against 225
  and 250. The entry next to leave VRAM had its copy every time it was reclaimed (90, 91, 23, 23 times).
- No request errors, transfer or verify failures, and no restore or flush waited on a copy.
- **Limits:** nothing was restored or promoted in any run, so this says nothing about benefit; one overlap size; two
  runs an arm; the tier tick's own time is not reported by the engine and was not measured on cards; per-step times
  were not recorded.

**`copy_ms` and `copy_ms_max`** (`/sessions`) run from just before a copy batch is queued on each card's transfer
stream, ordered after everything already queued on its compute stream, to the moment the step loop sees every card's
copy done. It looks once an iteration without waiting, so usually at a step's end. They therefore include waiting
behind compute and the delay in noticing, and are **not** transfer time or time anything stalled: batches averaged
about 0.6 s in the prefill runs, whose prefill steps averaged about 0.67 s, and 0.11 s while decoding. The longest was
2.2 s. Only the flush that makes room waits for a copy; no run had one. With per-step times not recorded, the longest
batch cannot be placed against a particular step.

## Cards: the earlier methods (`gpu-decode-prefill.txt`)

**These runs used the experiment branch's binary (`f1b1479c9`), not `overlap`.** Three cards (two gfx1100, one
gfx1201), `qwen27b-tp3-long-q8` scaled to 1/8 (`max-model-len` 114,688, `gpu-headroom-mib` 10240).

- A: 8 decoding streams for 180 s with one client sending new 8,000-token prompts, two rounds. Decode step is the gap
  between streamed chunks. Median: off 39.05 and 39.06 ms, `copy-all` 39.07 and 39.07, `owner+stable` 39.43 and 39.49,
  `owner:1xres` 39.85 and 39.82. p99: off 112.51 and 111.95 ms, `copy-all` 113.61 and 113.65 (about 1.1 ms above),
  `owner+stable` 113.34 and 113.23, `owner:1xres` 114.12 and 114.64. The `owner` methods' extra median was put down to
  their scan of the overlap each tick, which `overlap` does not do; that is not measured yet.
- P: the prompt client alone for 120 s, order off, copy-all, stable, 1xres, 1xres, stable, copy-all, off. Median
  prefill rate: off 2,468.8 and 2,471.5 tokens/s; `copy-all` 1.2% lower, `owner+stable` 1.1%, `owner:1xres` 1.4%.
  Copy batches were in flight for 38 to 58 s of each 120 s.
- Every run: no request errors, transfer failures or verify failures.
- No retention run on cards yet, for these or for `overlap`.
