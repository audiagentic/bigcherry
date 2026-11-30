# RSC30 slice 2: the overlap cache method

2026-12-01. Plan RSC30, design `docs/design/radiance-kv-cache-methods.md`. Patch `rad0082_kv_cache_method` in
`experiment.tier-offload`. `overlap` is not yet run on cards; `copy-all` stays the default.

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
| `overlap` (reserve) | 8,332,816 | 1,069 | 109,243 / 346 (0.32% not) | 343 |
| `overlap` (step) | 8,375,088 | 1,034 | 109,534 / 622 (0.56% not) | 608 |
| `overlap` (batch) | 8,592,320 | 1,056 | 107,633 / 508 (0.47% not) | 512 |

- Every size reuses at least as many tokens as `copy-all` in all 18 cells.
- **Whole returns are fewer than `copy-all`'s in 6 cells** for at least one size. At the reserve size, in 4: host 131,072
  1.5x zipf 75 against 79 and 3x zipf 122 against 142; host 65,536 1.5x hot 59 against 62 and 3x zipf 65 against 68. The
  largest gap at any size is host 131,072 3x hot at the step size, 123 against 151 (155 at the reserve size).
- One cause, checked on three cells (host 131,072: 3x hot, 1.5x zipf, 3x zipf) with a temporary counter: none of
  `copy-all`'s partial returns is short by 8 entries (two turns) or less, while 17 of 70, 10 of 39 and 25 of 103 of
  `overlap`'s (reserve size) are. A conversation's newest turn has never been come back to; with the permanent part full
  it ties with an older entry that has not either, and on a tie the older one stays. Admission by reuse count so turns
  some whole returns into returns short by their last turns. It does not explain every partial return (42, 28 and 72
  of those missed over half the history). The admission rule is left as it is.
- Which size reuses most depends on the cell. With the two smaller hosts the smaller sizes reuse more on strict carousel,
  more than twice as much at host 32,768, and mostly on zipf. At host 131,072 the step size reuses less than the reserve
  in all six cells and the copy-batch size in four of them. The smaller sizes leave the entry next to go without a copy
  1.5 to 1.8 times as often, still under 0.6% of reclaims.
- The invariant checks found nothing broken, including prefix closure (no chain has a missing middle). In these grid runs
  they are **sampled**, about 40 times a cell, not run after every change; the recorded traces, run under `overlap`, check
  after each operation, and the contract cases at the points they name. Closure does not mean host memory holds every entry that left VRAM:
  admission by reuse count refuses some.

### The retention fixes (`carousel-grid-retention-fixes.txt`)

The first grid of this slice looked for the host's oldest leaf among only its 64 oldest entries, so a long run of
entries with children hid every victim: admission then skipped the comparison and a short front got no room. It also
kept the copy of an entry used while that copy was out. With both fixed, per cell before and after is in the file;
`copy-all` is unchanged in every cell. The sums rose at all three sizes (reserve +208,624 tokens), but not in every cell:
reused tokens fell in 2 cells at the reserve size, 6 at the step size and 5 at the copy-batch size. The largest change is
host 131,072 1.5x strict carousel, 221,440 to 398,832 at the reserve size.

### Against the earlier experiment figures (`carousel-vs-experiment.txt`)

**`overlap` is not shown equal to `owner+stable`.** The experiment's figures were measured with an overlap sized by the
**prefill step**, not by the scheduler's reserve that `overlap` uses; it counted reuse at lookup, where `overlap` counts
publications of an entry already indexed; and its test program planned copies without asking whether any were waiting,
which the engine does ask. So the two are not a controlled comparison. Summed over the same cells it reused 8,695,280
tokens, against 8,332,816 for `overlap` at the reserve size (4.2% less) and 8,592,320 at the copy-batch size (1.2% less),
the gap at the reserve size split about evenly between the strict carousel and the hot and zipf cells. Single cells differ
by more in both directions (host 32,768 strict carousel at the reserve size: about half).

Those figures come from commit `9d5734441`, rebuilt here and matching exactly. The planning difference alone moves
`copy-all` on the host 32,768 1.5x carousel cell from 8,704 reused tokens to 224.

## Step-thread cost, no GPU (`cost-bench.txt`)

`tests/cost_bench.cpp`: about 860,000 indexed entries, host half that size, 400 ticks, two runs. Neither method removed
an entry.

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
the release rose from about 6.3 to 7.7 ms and publication's median from about 108 to 126 us. The bench is a synthetic
pressure pattern, so these are costs of the code paths, not a prediction of step time on cards.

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
- No retention run on cards yet.
