---
id: RSC63
order: 2
plan: run-serving-configuration
state: completed
created-at: '2026-12-26T22:36:39.956568+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: M
---

# Fast model start with a cold page cache: direct, parallel reads for helper experts and the n-gram table

## Description

flashnext-4gpu took 553 s to start in Gate E of 2130.4.0. The same layout normally takes 78 to 132 s. The start is a chain: the engine waits until every helper has loaded its experts, then copies the n-gram table, then reads its own weights. The stage times add up to the whole start.

| Stage | Slow start | Good start, 26 December | How it reads |
|---|---|---|---|
| XTX helper experts, 22.8 GB each, both at once | 421 s (read 399 s) | 50 s (read 38 s) | one thread, one buffered read of about 317 KB at a time, in use order |
| n-gram table, 47.7 GiB | 121 s | 21 s | 16 threads, buffered |
| Engine weights, 20 GiB | 7.0 s | 3.7 s for 11.4 GiB | direct, queued, in file order |

The engine's own weights came at 3.1 GB/s right after the table came at 0.4 GB/s, from the same file and drive. So the drive was able to do it at that moment; the way of reading differs. The helpers began near 300 MB/s each and fell to 35-90 MB/s after about ten seconds.

Proven: the order of the stages, their times, one read at a time in the helpers. Not proven: how much of the slowdown came from builds writing to the same drive (eleven linkers ran at the start) and how much from buffered reads with memory full of cache. Both point to the same change.

## Steps

1. [x] Helper: read the experts of a layer in file order with several direct reads in flight, one layer ahead of the upload. Component moe-remote.
2. [x] Engine: the n-gram copy reads the container directly, as the weight load already does. One patch to `table_copy_fill`.
3. [x] One start line that gives the rate of each stage, so a slow start names its cause.
4. [x] Card starts, below. Also report step 2 upstream if it wins; the owner approves and posts.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

r3_moe_worker.cpp already records MapWait with zero bytes and worker_bootstrap_timing.h aggregates overlapping layer counters. Report wall intervals at the engine stage boundaries. For table and weights use successful payload bytes / elapsed nanoseconds (decimal GB/s). Show helper wait and unattributed time as durations, never invent a rate for waiting or sum parallel helper times. Count a table hit separately from a copy. Suppress rates with no bytes or zero elapsed. One summary at successful startup. Test with synthetic clocks, cached and absent table, no helpers and overlapping workers. Verify on the next normal start only. Document fields and units in the serving start-log reference and update the RSC63 results. Upstream contact only on owner request.

## Results (27 December 2026)

Step 1 merged as #3891 and step 2 as #3890 (patch rad0146, now in `serving-core`). flashnext-4gpu, quiet host, from `bc-serve serve` to a healthy engine; "new" carries both steps.

| Start | Build | Container pages | Start, s | Table copy, s |
|---|---|---|---|---|
| 1 | main | dropped | 98.2 | 24.0 |
| 2 | new | dropped | 70.7 | 20.6 |
| 3 | new | dropped | 55.6 | 20.0 |
| 4 | main | dropped | 156.1 | 27.8 |
| 5 | main | kept | 86.9 | 21.0 |
| 6 | new | kept | 55.5 | 20.6 |

Known answers 8/8 long and 8/8 short on every start, no faults, equal expert counts a helper. One start each of qwen4-tp2-xtx-iq8r (40.5 s) and nemochonk-tp3-xtx (43.5 s) passed the same answers. Every new start was faster than every main start; main varies from 98 to 156 s, so the size of the gain is not settled. Step 3: `bc-serve` logs each stage's bytes and rate after the start canary; read it in the next start made anyway.

**Step 3 seen on cards (28 December).** One flashnext-4gpu start of a current lane build, through health and a clean stop:

```
bc-serve: start 141.0 s; helpers 22.8 GB in 22.7 s (1.01 GB/s), 22.9 GB in 23.0 s (1.00 GB/s), 3.4 GB in 4.9 s (0.70 GB/s); table 51.2 GB in 48.6 s (1.05 GB/s); weights 21.5 GB in 13.9 s (1.55 GB/s); rest 55.6 s
```

This start measured its plan first and the host was not quiet, so its times are not a comparison with the table above.

## Detailed Solution & Technical Design

**Bound.** Helpers 49 GB, table 51 GB and engine weights 21 GB at 3.1 GB/s: 16 + 17 + 7 = 40 s from a cold cache. Upload and relayout take 10-16 s a helper today and run beside the reads. So about 45 s, cold or warm, is the target; overlapping the stages cannot beat the drive and is not planned. **With the files cached** the drive is not the limit: helpers took 50 s, the table 21 s and the weights 4 s, over different links. Read step 3's stage rates in the warm starts. If the table copy still takes more than 5 s and the helpers are not limited by host memory, plan the table copy beside them as its own step; it must fit the free host memory.

**Step 1, helper.** New header `expert_reader.h` in moe-remote.
- Input: the planes of the experts the layer's runtime map gives this helper. Sort by file offset, join neighbours whose gap is under one read, cut into pieces of at most 8 MiB. No other knob.
- Eight readers with `O_DIRECT`, 4 KiB aligned offset, length and buffer; the file's last partial block is read buffered. If the file system refuses `O_DIRECT`, read buffered and drop the pages after use. Say so in the log.
- Two layer buffers: the readers fill layer n + 1 while the main thread lays out and uploads layer n. A layer whose bytes exceed the buffer is read in parts. Buffers come from ordinary memory, are counted in the start's memory check and are freed before `ready`.
- `load_plane_data` takes a plane from the buffer when it is there and otherwise reads as today. Live moves keep today's path. Slot numbers and upload order do not change, so the card holds the same bytes at the same places.
- Layers whose map has not come yet are not read ahead. An error in a reader fails the layer as a failed read does today. A stop request ends the readers before the next piece.

**Step 2, table.** In `table_copy_fill` each reader opens the container with the engine's `DirectFile` (`RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED`), one object a thread, since its fallback buffer is not shared safely. Destination and piece starts are already 2 MiB and 64 MiB aligned; `foff` must be 4 KiB aligned, otherwise keep today's read. `drop_range` only when buffered. The end check stays. The locked, shared-file and disk variants use the same function and gain too.

**Step 3, log.** One line when the start ends: helper wait, table, weights, rest, each with bytes and GB/s. The helper's line exists already.

## Code Samples & Guidance

```cpp
struct Piece { uint64_t off; uint32_t len; uint64_t at; };   // file range -> place in the layer buffer
std::vector<Piece> plan_reads(std::vector<Range> planes, uint32_t max_piece, uint32_t align);  // pure, tested without a card
```

## Files

- `engines/radiance/components/moe-remote/expert_reader.h` (new), `moe_remote_gpu.h` (`load_layer`, `load_plane_data`), `r3_moe_worker.cpp` (next layer's map), `worker_bootstrap_timing.h`
- one new patch for `core/format/table_copy.cpp` and the start line
- `engines/radiance/components/serving` only for the memory count of the two buffers

## Validation

Without a card: planned pieces cover every plane exactly once, joins and cuts at the limits, unaligned planes, last partial block, refused `O_DIRECT`, a short read, a stop in the middle. A layer loaded both ways gives equal bytes.

On cards, flashnext-4gpu, quiet host, each start with the container's pages dropped first (`posix_fadvise` on the file, checked with `fincore`) and once with them kept: main, new, new, main. Record drive rate and free memory once a second. Then one pair with a compile running on the efficiency cores, which shows what builds cost. Known answers right, no faults, same experts a helper. One start each of qwen4-tp2-xtx-iq8r and nemochonk-tp3-xtx to see that no other start gets slower.

## Effort & Risk

M. Step 2 is small and can ship first. Risk: more host memory during the start (two layers, up to about 1.2 GB a helper) and more load on the drive for other programs. Rejected: larger kernel read-ahead (the experts are not contiguous), a warm-up pass over the file (reads it twice and needs the memory), waiting with the start until builds end.

## Standards



## Acceptance Criteria

- Cold start of flashnext-4gpu with a quiet host is faster than main in both orders, warm start not slower.
- Every stage's rate is in the start log.
- The helper's bytes on the card are the same as before.

## Notes

## Change Log

- 2026-12-26T22:36:39.956568+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T22:30:44.941123+00:00 (state-transition): State: pending → completed
