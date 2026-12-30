---
id: RSC71
order: 4
plan: run-serving-configuration
state: in_progress
created-at: '2026-12-29T18:38:05.110282+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: M
priority: P2
---

# Shorter start of Flash-Next on four cards

## Description

The owner, 30 December: a start of Flash-Next "seems long regardless".

One start of release 2140.0.0 on a fresh work root, from its logs:

| Part | Time | Data | Rate |
|---|---:|---:|---:|
| Measuring the layout, first start only | 26.6 s | | |
| Experts onto the three helper cards, all at once | 17.4 s | 49.1 GB | 2.8 GB/s together |
| N-gram table into RAM | 20.3 s | 51.2 GB | 2.5 GB/s |
| Engine weights | 7.8 s | 21.5 GB | 2.8 GB/s |
| Everything else | about 9.7 s | | |
| **Whole start** | **81.8 s** | 121.8 GB | |

So a second start of the same layout should take about 55 s. RSC63 measured 55.5 and 55.6 s.

**What this rules out.** The start line shows a rate for each helper, which looks like one third of the speed. They load at the same time, so together they are as fast as the engine's own load. Loading helpers and engine together cannot help either: all three parts read the same file from the same drive, one after the other, at the drive's speed.

**The drive is the limit.** Raw reads of the Flash-Next file, without our code: 1.95 to 2.9 GB/s, with 4 to 64 reads at once and no other traffic. Other model files on the same drive gave 1.8 to 4.2 GB/s. The drive's link allows about 7 GB/s. Each was one short read, and file age did not explain the order. At 2.8 GB/s the 122 GB need 44 s, whatever the order.

What remains is to read less, to read a faster copy, or to skip the measuring.

## Steps

1. [x] **Say it in the start line.** Split "rest" into measuring and the remainder, and add the total read rate of the helpers. Card-free.
2. [ ] **Is it this copy of the file?** Copy the model file to a new place on the same drive and compare the raw read rate of both, three times each, in turn, with nothing else reading. The first comparison is under Validation. The drive keeps new data in a fast area for a while, so repeat it after 00:00:39 UTC on 31 December, then delete the copy (114 GiB). If the copy still reads at 4 GB/s or more, replacing the file saves about 13 s a start.
3. [x] **Keep the n-gram table between starts.** Not now, the owner decided on 30 December. It moved to [RSC73](RSC73.md), together with giving the memory back by itself.
4. [x] **Shorter measuring on a first start.** Closed: nothing to save on this layout. The archived 82.2 s start of 2140.0.0 already used a single measurement, not two rounds as first written here. The prediction gave a host pool of 12,042 MiB. The engine-first plan was then refused at an expert reservation of 5,724 because one helper would have been empty (`helper_would_be_empty`), so there was no second pass to remove. This holds for this layout and start only.
5. [ ] **Name the rest of the start.** 7.8 to 9.3 s have no name yet. Checked on 30 December: the logs cannot give the engine's own setup time. The helpers' load times are sums of overlapping scopes with read-ahead outside them, and the engine's reading and rearranging overlap. Load time minus reads (5.4, 5.0 and 6.2 s) is therefore only a remainder, not a measured part, and the start line must not name it. Next: read the present line on a Flash-Next start that is made anyway, and decide there whether a new time stamp in the engine is worth it.

Order: 5 now, the last reading of 2 on 31 December. The item closes with them.

**For the owner to know:** a second or faster drive for the models is the only thing that shortens every start a lot. At 7 GB/s the reading takes 17 s instead of 44. That is hardware, not a step here.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Step 1: tests with this start's logs, with a replayed plan (no measuring), without helpers and with a reused table. Step 2: rates in a table. Known answers after every changed start.

### Start report and initial read comparison

Replaying saved 2140.0.0 Flash-Next logs gave 24.9 s measuring and 49.1 GB across three helpers in 18.7 s (2.63 GB/s together) on an 82.2 s start. Two stored-plan starts took 62.2 and 72.3 s and showed no measuring phase. The remainders were 10.8, 9.2 and 10.5 s, so the 95% target is still open.

On 30 December 2026 the original file and a new copy on the same drive were each read in full three times, alternating original then copy. Each read used eight threads with direct 4 MiB reads over 121,969,901,568 bytes. The drive recorded no other reads in the first five passes and 4 KiB extra on the last.

| File | Pass 1 (GB/s) | Pass 2 (GB/s) | Pass 3 (GB/s) | Median (GB/s) |
|---|---:|---:|---:|---:|
| Original | 1.98 | 2.79 | 2.57 | 2.57 |
| Fresh copy | 3.54 | 3.26 | 2.53 | 3.26 |

The copy stayed below 4 GB/s and lost its lead on the last pass. Keep the original. Repeat on the same extents after 00:00:39 UTC on 31 December before closing step 2.

### Where the remaining time goes

The same three archived starts give the following intervals in seconds. The runtime identity check and helper startup come from the session phase record. The interval after planning and the canary use whole-second event timestamps.

| Interval | First | Reuse 1 | Reuse 2 |
|---|---:|---:|---:|
| Runtime identity check | 1.710 | 0.002 | 0.002 |
| Planned to first helper process (approximate) | 2 | 2 | 2 |
| Starting the helper processes | 1.214 | 1.218 | 1.217 |
| Engine start to healthy | 52.01 | 58.01 | 68.01 |
| Within that interval, model load | 51.0 | 57.5 | 66.5 |
| Engine interval left after helper load, table and weights | 5.4 | 5.0 | 6.2 |
| Known-answer check after healthy, outside the start line | 3 | 2 | 2 |

The engine rows overlap. Layer-map waits overlap helper loads too. The logs give no independent time for loading code or warming up. The line now names runtime identity and helper startup when each exceeds one second. This leaves about 7.8, 8.0 and 9.3 seconds in the remainder.

### Shared n-gram table feasibility

These findings now belong to [RSC73](RSC73.md). Radiance subtracts bytes in a ready shared file when deciding what memory it must allocate. The serving plan records one full ngram_table per model, independent of rank count. The launcher still counts that table against current free memory. Its credit for retained conversation files does not cover a retained table. A matching shared table needs reuse accounting to avoid budgeting the same physical pages again, and the placement enum needs a shared directory option.

The host's /tmp is a writable 95 GiB tmpfs with 94 GiB free at inspection. The 32 GiB /dev/shm cannot hold the 47.68 GiB table. Keeping it could save about 20 seconds per switch at the cost of about 48 GiB of RAM until released. No shared file was created.

## Effort & Risk

Small. What is left is one reading of the drive and names in the start line.

## Standards



## Acceptance Criteria

- [ ] The start line explains at least 95 % of the start time by named parts.
- [ ] Step 2 is done or closed with its numbers.
- [ ] No start is slower and no answer changes.

## Notes



## Change Log

- 2026-12-29T18:38:05.110282+00:00 (created-by): Created by bigcherry-3
- 2026-12-30T00:23:22.073332+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T00:27:16.812974+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-30T00:31:01.750510+00:00 (updated-by): Updated: section:validation
- 2026-12-30T03:50:55.488502+00:00 (updated-by): Updated: section:steps, section:effort_risk, section:acceptance_criteria
