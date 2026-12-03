# RSC30: the mixed-card host-RAM KV tier at full size (262,144-token sessions, 940K-token pool)

Plan item RSC30. Runs of 2026-12-01 (UTC), one `gpu` lease per run. Build: main at b334c2d14 plus the experiment.tier-offload
patches (rad0076, rad0078 to rad0082, rad0084 and rad0085; rad0083, early publication, was not part of that build); config `qwen27b-tp3-long-q8` at max-model-len 262,144 (two gfx1100 ranks and one gfx1201 rank), bf16/int8
KV, prefill governor, KV pool 942,016 tokens with the tier off and 940,672 with it on. Cache method `overlap` (copies while the
card is busy, restore at admission) unless stated; `copy-all` was not part of the full-size runs. The companion page
`2026-12-02-rsc30-reply-stability` explains why replies are compared only at equal cached counts and at stock power.

## Memory attempts that failed first

| Attempt | Host KV | Result |
|---|---|---|
| exact-1 | - | refused at the plan: the managed config had kv-tier-verify among the engine options; it belongs to `x-bigcherry.memory` ("kv-tier-verify belongs to x-bigcherry.memory in a managed config") |
| exact-2 | 83,968 MiB | MemAvailable 174,990 MiB at the start against a requirement of 110,592 MiB, then, as the engine pinned its host pool (checkpoint-slot store 11.94 GiB, host KV 83,968 MiB), MemAvailable fell to 84,313 MiB and the kernel began swapping other pages out. The swap guard stopped the server through bc-serve when 81 MiB had been swapped out; the swap-out counter reached 1,326 MiB before the stop completed. No hang, no data loss. |
| exact-3 and later | 61,440 MiB | pins fit: MemAvailable minimum 82,220 MiB, swap-out 0 |

Reading (interpretation, not a measured cause): MemAvailable counts reclaimable page cache, but a pinned allocation needs free
pages, so the start looked like it fit. The gate used from exact-3 on is MemFree, not MemAvailable: start only when MemFree is at
least 4,260 + the snapshot store + host KV + 29,440 + 16,384 MiB, about 123,800 MiB for exact-3 (MemFree 170,360 MiB, need 123,812). 61,440 MiB host KV
departs from the usual rule (ram_fraction 0.7 of what the machine can hold gives 52,675 MiB for the full-size fixture); it was chosen so
that the pins fit with the page cache present. A sizing rule and an admission check that look at MemFree, not only MemAvailable, are
a production follow-up; nothing was changed in production code here.

## exact-3: full-size restore run that restored nothing (NOT PASSED)

Overlap, host KV 61,440 MiB, verify all, efficient power. Six conversations (one of 231K tokens, five of 41K), turns 1-3, eleven
competitors of 110K tokens, then the returns (turns 4-6). Result: all six returns came back with cached 0 (143.1 s first token for the 232K
conversation and 20-22 s for the 42K ones, recomputed); restores 0, verify_checked 0. The run was stopped when c0 turn 5 differed from base1
at token 14, but the criterion was invalid: that turn's turn 4 had been recomputed cold while the baseline resumed, and the two baselines
themselves differ in 9 of 36 replies with nothing restored (the earlier statement that the baselines were identical was a misreading of a log tail). Health: no hang, no engine error lines, tier failures 0, swap-out 0, MemAvailable minimum 82,220 MiB.

Why nothing was restored (source reading and arithmetic, then confirmed by the counters): this hybrid (linear-state) model resumes a prefix
only from a snapshot slot, not from KV alone.

- Slots = max-num-seqs x (retention ladder rungs at max-model-len / checkpoint-interval + 1) = 8 x (8 + 1) = 72, 169.78 MiB each. Managed
  serving always plans that number and refuses a different value in the file.
- Snapshots are taken every checkpoint-interval (4,096 tokens) plus a tail one. Retention (geometric backoff) only runs when the store is
  full; then the globally least recently used snapshot goes. After retention a conversation holds about 4 snapshots at 16K, 5 at
  17.5K, 6 at 42-65K, 7 at 110K, 8 at 262K.
- The slot model predicted the measured store_full evictions exactly: 24 after competitor 9 and 38 after competitor 11 (measured 24
  and 38). After competitor 9 all six conversations were still resumable; after competitor 11 none.
- host_bytes reached the cap (77,242,433,536 B: 80,248 entries of 802,816 B plus 72 snapshots of 178,028,544 B) with host_drops 0 and
  held_back 0: room was made by releasing duplicate host copies of entries still in VRAM, which are not counted as drops. So the 61,440 MiB
  arena filled without losing host-only KV in this run.
- Code finding (reading only, not observed in this run): admission restores before the prefix lookup and the restore plan does not look at
  snapshots, so host KV past the deepest surviving snapshot is copied back and then recomputed. Candidate defect; the fix direction is
  to cap every restore at the deepest surviving snapshot, make entries no remaining chain can resume through the first to be given up,
  and count admissions without a snapshot.

Slots in production (tier off, same 72) bound how many idle conversations stay resumable regardless of the host tier: about
(72 - 1) / rungs + 1, minus slots used by other requests: roughly 15 conversations at 17.5K tokens, 12 at 42K and 65K, and from about 100K the
VRAM pool is the limit first (3 sessions at 262K). Derived from code and the checked slot model, not measured in production.

## Restore correctness: PASSED at stock power and at XTX-only efficient power

Shape: six conversations (one of 231,552 resumable tokens, five of 40,960), turns 1-3, then four 240K-token competitors (960K tokens, more
than the 940K pool) so that each conversation's latest session is off the card (precondition per conversation: on_device 0, on_host
> 0, resume_tokens > 0, all met), then turns 4-6. Overlap, host KV 61,440 MiB, kv-tier-verify all, 72 slots, drafter on.

| | restore-1 (stock power) | restore-2 (XTX efficient, R9700 stock) |
|---|---|---|
| reference (tier off, same power) | restore-ref | restore-ref-x |
| turns identical to reference at equal cached count | 72 of 72 (36 base turns, 36 after the pushes) | 72 of 72 |
| turns with unequal cached counts / differing | 0 / 0 | 0 / 0 |
| restores (engine counter) | 6 | 6 |
| entries promoted / tokens restored | 27,476 / 436,352 (= 231,552 + 5 x 40,960) | 27,476 / 436,352 |
| verify checked / failed | 82,428 / 0 | 82,428 / 0 |
| failures, host_drops | 0, 0 | 0, 0 |
| entries copied to host after the return phase | 114,865 | 114,865 |
| host bytes after the return phase | 77,242,433,536 | 77,242,433,536 |
| first token on turn 4 | 4.04 s (231K), 1.30-1.32 s (41K) | 4.09 s, 1.30-1.32 s |
| first token of the reference's turn 4 (resumed from VRAM) | 0.67-0.69 s | 0.67-0.69 s |
| step-thread time in restores (host time under the scheduler lock, not link time) | 4,816 ms for 6 restores | 4,853 ms for 6 restores |
| health | no hang, no engine error lines, swap-out 0, MemAvailable minimum 84,120 MiB | swap-out 0, minimum 83,742 MiB |

Every turn-4 return came back at the reference's full cached count (231,552 / 40,960): restored, not recomputed. The per-request counter
deltas lag one request (a restore appears in the next request's delta); totals are exact, and the cached count per request is the
direct evidence. restore-ref and restore-ref-x agree with each other (72 of 72 turns identical). The efficient R9700 setting was not used
in these two runs, so they show the tier is correct, not that production outputs are stable under efficient power.
Scope: one shape, six conversations, overlap, production's 72 slots; not a soak. The copy-all method was not run at full size.

## B D D B: tier off against overlap under pressure (reuse-pressure-72)

Fixture: nine conversations in 29 requests (three conversations with a first prompt of about 237K tokens and six of about 121K, then returns,
one-shots of 2,048 tokens, a hot return, a fan-out and a burst), working set 1,429,963 tokens against a pool of 942,016 (pressure), within production's 72 snapshot slots; prime phase
then return phase; send interval 65.73 s, last send at 920 s; host KV 61,440 MiB (52,675 by rule; see above). Power: XTX pair efficient
(-125 mV, 2,500 MHz), R9700 stock, checked per arm; drafter on (depth 3); verify off in the overlap arms. Order B, D, D, B in four
separate starts with 120 s gaps, one lease each. Run records and result rows:

| Arm | Cache | Start (UTC) | Run record | Row |
|---|---|---|---|---|
| b1 | off | 18:38 | f724a641c1001d698213918a7f74fe28d9234b483da565b7ae7dfbf00d5652fa | e0bc921a9af1415f |
| d1 | overlap | 19:25 | facd1b0ba82adf530176f348d55c5015ebf8816d006c8a0e42dc8aedcea9bce3 | 0044127c2ba64c59 |
| d2 | overlap | 19:58 | 242b18d70939d93ca053cbadbe02ff416e3f1f74882dd3fcd3c741578d49db85 | 3bcba77f357c47b3 |
| b2 | off | 20:32 | c67b73f7160a21e409c13110ee5fb0b626e19fa3c09fdf13ff9349763ac13eda | f383fe8f28e34e6a |

Return phase (the reuse the tier is for), steps and TTFT separately:

| | b1 off | b2 off | d1 overlap | d2 overlap |
|---|---|---|---|---|
| decode step p50 / p95 / p99 (ms) | 28.39 / 37.14 / 42.69 | 28.39 / 35.34 / 42.27 | 28.11 / 35.69 / 49.07 | 28.11 / 38.27 / 48.59 |
| decode steps in the phase | 522 | 590 | 675 | 673 |
| TTFT of returns, p50 / p95 (s) | 60.4 / 143.7 | 59.0 / 134.9 | 1.25 / 1.80 | 1.25 / 1.80 |
| whole returns (of 10 sampled) | 1 | 1 | 7 | 7 |
| tokens served from cache / computed (all requests) | 609,472 / 2,415,126 | 609,472 / 2,415,126 | 1,572,928 / 1,451,670 | 1,572,928 / 1,451,670 |
| prefill tokens computed (run metric) | 984,267 | 984,267 | 20,811 | 20,811 |
| tokens restored | 0 | 0 | 964,432 | 964,432 |
| pool evictions | 39,054 | 38,216 | 0 | 0 |
| mixed / prefill steps, p50 (ms) | 820 / 1,052 | 765 / 1,011 | 556 / 706 | 551 / 742 |
| mixed / prefill step counts | 55 / 454 | 34 / 470 | 4 / 19 | 4 / 19 |
| entries copied to host in the phase (bytes) | 0 | 0 | 26.15 GB (32,575) | 26.15 GB |
| entries issued by step kind: idle / prefill / decode | 0 | 0 | 25,131 / 256 / 6,932 | same |
| MemAvailable minimum, swap-out | 141,222 MiB, 0 | | 84,089 MiB, 0 | 83,454 MiB, 0 |

Prime phase (the pool filling): decode p50 28.39 and p95 35.69 in all four arms; decode p99 41.85 (b1), 36.41 (b2), 53.14 (d1), 47.63
(d2); entries issued idle 22,844, prefill 50,665, decode 0 (both D arms); 58.81 GB copied to host; prefill and mixed steps equal
across arms (prefill p50 1,105 / 1,062 off, 1,105 / 1,116 overlap).

Reading.
- The tier removes the recomputation: first token on returns 60 s -> 1.25 s p50 and 144 s / 135 s -> 1.80 s p95; 964,432 tokens restored
  instead of 984,267 prefill tokens computed (20,811 left); pool evictions go to 0.
- Decode p50 and p95 do not regress (p50 28.39 off vs 28.11 overlap; p95 inside the spread of the two off arms: 35.3-37.1 off, 35.7-38.3 on).
- Decode p99 is higher with the tier on in both D arms: +6 ms in the return phase (49.07 and 48.59 against 42.69 and 42.27) and +6 to +17 ms
  in the prime phase. By rank, D has at least 7 decode steps at or above 48.6 ms in the return phase against at most 5 above 45 ms in B.
  The slow steps also occur in the prime phase where no copy was issued in a decode step, so issue-in-decode pacing is not the whole
  explanation; copy traffic in flight during decode (copies issued in idle/prefill steps, restores in the return phase) is the likely
  one. The records do not hold the raw step-histogram bins, copy_ms_max or paced, so this is not attributed.
- Whole returns: 7 of 10 with the tier (3 not whole, first token 2.2 s instead of 1.3 s) against 1 of 10 without.
- Not measured in these runs: host bytes at the end, store_full and host_drops (not kept by the runner); restore latency beyond first token.
- Caveat on counts: the arms are separate starts with the same fixture and power; reply identity across arms is information only (concurrent
  requests, the batch composition differs; replies are exact at 16-19 of 29 in every arm).

Attribution plan (design only, nothing built): split the decode step histogram by "a copy or restore was in flight during this step" and
by "issued in this step", keep the raw 1%-wide bins, copy_ms_max, paced, host bytes against the cap, store_full, host_drops and restore
latency in the phase facts, then one more overlap run to see which class of decode steps holds the tail. Step-path cost: a few relaxed
loads and one atomic increment, no new lock.

## Start times, tier off against on (engine start to ready, from the session records)

tier off 16.0 s (b1, b2, restore-ref), tier overlap 20.0 s (d1, d2), tier overlap with verify 22.0 s (restore-1); drafter off with tier off
18.0 s; TP2 14.0 s. Plan measurement adds 1.3-5.0 s when no stored plan matches (a tier-on plan needs the 3,449 MiB host pool and the
72 slots, so a plan stored without the tier is not reused).

## What remains

- The soak (tier overlap, verify all: at least 60 prompts of 130K tokens beside continuous decode with restores, ten segments each with its
  own lease) was not run; 0 of 60 would bound only this event type.
- The attribution run above; production defect candidates (restore past the deepest snapshot; sizing rule and admission check on MemFree).
- Slot count: 72 is fixed by max-num-seqs x (rungs + 1) under managed serving; a larger count means a config change in max-num-seqs or a code
  change, and each slot is 169.78 MiB of pinned memory.
- copy-all at full size, and efficient-power stability of the tier path (the reply-stability page).

## Later sizing follow-up (RSC33)

The host-tier configuration now supports explicit cache/session multipliers and a named system
reserve; see the [current serving contract](../../reference/engines/radiance/SERVING_MANIFEST.md).
Its room calculation includes MemFree as well as MemAvailable. This follows the free-page concern
above; it does not establish the cause of the recorded startup stalls or a safe registration size.
A model-free host-pool registration timing probe remains required to derive a pin-capacity guard.
The measurements and conclusions above are unchanged.
