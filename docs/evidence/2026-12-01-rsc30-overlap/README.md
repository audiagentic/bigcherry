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
| `overlap` (reserve) | 8,124,192 | 1,042 | 110,847 / 326 (0.29% not) | 323 |
| `overlap` (step) | 8,311,888 | 1,028 | 110,046 / 590 (0.53% not) | 581 |
| `overlap` (batch) | 8,524,672 | 1,031 | 108,157 / 505 (0.46% not) | 509 |

- Every size reuses at least as many tokens as `copy-all` in all 18 cells.
- **Whole returns are fewer than `copy-all`'s in 6 cells** for at least one size. At the reserve size: host 131,072 1.5x
  hot 94 against 95 and zipf 74 against 79, 3x zipf 128 against 142; host 65,536 1.5x hot 59 against 62, 3x zipf 66
  against 68. The largest gap at any size is host 131,072 3x hot at the step size, 124 against 151 (154 at the reserve
  size).
- One cause, checked on three cells (host 131,072: 3x hot, 1.5x zipf, 3x zipf) with a temporary counter: none of
  `copy-all`'s partial returns is short by 8 entries (two turns) or less, while 18 of 71, 11 of 40 and 25 of 97 of
  `overlap`'s (reserve size) are. A conversation's newest turn has never been come back to; with the permanent part full
  it ties with an older entry that has not either, and on a tie the older one stays. Admission by reuse count so turns
  some whole returns into returns short by their last turns. It does not explain every partial return (42, 29 and 70
  of those missed over half the history). The admission rule is left as it is.
- Which size reuses most depends on the cell. With the two smaller hosts the smaller sizes reuse more on strict carousel,
  more than twice as much at host 32,768, and mostly on zipf. At host 131,072 the step size reuses less than the reserve
  on hot-set, zipf and 3x carousel, and the copy-batch size less on four of those five cells. The smaller sizes leave
  the entry next to go without a copy 1.5 to 1.8 times as often, still under 0.6% of reclaims.
- No invariant was broken in any run, including prefix closure: no chain has a missing middle. That does not mean host
  memory holds every entry that left VRAM: admission by reuse count refuses some.

### Against the earlier experiment figures

The `owner+stable` figures in `../2026-12-01-rsc30-cache-method-seam/carousel-production16c-stable.txt` were measured
with an overlap sized by the **prefill step**, not by the scheduler's reserve that `overlap` uses. Summed over the same
cells it reused 8,695,280 tokens, against 8,124,192 for `overlap` at the reserve size and 8,524,672 at the copy-batch
size. Most of the difference is on the strict carousel. Host 131,072 1.5x carousel stays well apart at every size
(221,440 to 306,272 against 413,552); its cause was not isolated. The two also count reuse differently: `overlap`
counts publications of an entry already indexed, the experiment counted lookups.

Those figures come from commit `9d5734441`, rebuilt here and matching exactly. Its test program planned copies without
asking whether any were waiting, which the engine does ask; the current one asks. That alone moves `copy-all` on the
host 32,768 1.5x carousel cell from 8,704 reused tokens to 224.

## Step-thread cost, no GPU (`cost-bench.txt`)

`tests/cost_bench.cpp`: about 860,000 indexed entries, host half that size, 400 ticks, two runs. Neither method removed
an entry.

| Per tick, median / p99 | `copy-all` | `overlap` |
|---|---|---|
| Tier tick (copy plan and landing, capacity pass, settle) | 147-152 / 194-268 us | 58-59 / 81-88 us |
| Scheduler's reserve trim, where it ran | p99 180-184 ms (17 trims) | 86-87 / 110-115 us (400 trims) |
| Room for 16 entries | 7 us / 177-178 ms | 16 / 20 us |

`copy-all`'s milliseconds are its walk of every resident entry for copied ones; `main` before prefix closure
(`c67672b69`) measured about 160 ms median for it under an earlier form of this bench that trimmed every tick. The bench is a synthetic pressure pattern, so these are costs of
the code paths, not a prediction of step time on cards.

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
