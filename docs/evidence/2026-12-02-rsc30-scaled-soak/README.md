# RSC30: scaled soak of the host-RAM cache (overlap, verify all), 8 segments at the shipped power

Plan item RSC30. 2026-12-02 (UTC), one `gpu` lease per segment. Build: main at b334c2d14 plus the experiment.tier-offload patches that
existed then: rad0076, rad0078 to rad0082, rad0084 and rad0085. rad0083 (early prefix publication) was **not** in this build: it was
merged afterwards (#2016) and has had no run on cards; the other two evidence pages of this date wrongly list it, corrected in the same
change. rad0084 and rad0085 have also changed since this build (#2016 times appends by published position, #2020 moved the copy
pacing rule into rad0083), so the patches as they stand on main are not the ones measured here.

## Why scaled

The full-size soak (60 prompts of 130K tokens beside decode, host KV 61,440 MiB planned) could not be started: with a download refilling the page cache
the host had 3 to 47 GiB free while 180 GiB counted as available, and the free-memory gate refused every start. The owner asked for
the same mechanisms at a fifth of the memory: overlap copying with the host arena full, push-out, restores under decode, verify all,
drops, snapshots. It does **not** cover pinning 60 GiB or more (the swap behaviour of such a start), 262K-token sessions, 231K-token
restores or the 72-slot snapshot arithmetic at that length: those are covered by the full-size evidence page
(2026-12-02-rsc30-ram-cache-fullsize) and its B D D B and 231K restore runs.

## Setup

`qwen27b-tp3-long-q8` (two gfx1100 ranks, one gfx1201 rank), `max-model-len` 32,768, `max-num-seqs` 4, `gpu-headroom-mib` 11,400 (the
headroom that left a **58,448-token** VRAM pool; fitted by plan reads: 12,000 gave 565 MiB of KV, 10,000 gave 175K tokens, 11,700 gave
33K tokens), 24 snapshot slots of 169.78 MiB (3.98 GiB pinned), host KV tier 8,192 MiB (host_cap 10.85 GB with the snapshots), overlap
method, `kv-tier-verify: all`, drafter on, power as shipped (engine log, every segment: R9700 210 W, -75 mV, -300 MHz; XTX pair -125 mV).
Each segment is its own start: 8 to 11 conversations of 9K to 27K tokens with planted facts (a date, a setting, an identifier at 5%,
50% and 95% of the document), primed cold, then 8 rounds of returns in shuffled order, each return the document plus a question about one
fact, two returns in flight at a time, beside a continuous decode stream (one request of up to 4,096 tokens, resent). A segment stops
only on a request error, a tier or verify failure, a decode error, engine error lines or swap-out above 64 MiB (guard). Host gate: the
host's MemAvailable of at least 33,000 MiB and the swap guard; a free-memory gate was refused and dropped for this footprint by decision of
the lead.

## Per segment

| Segment | Conversations | Working set tokens (x pool) | Returns | Restores | Tokens restored | host_drops | verify checked / failed | store_full | copy_ms_max | Decode p50 / p95 / p99 (ms) | Swap-out (MiB) | Decode requests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 168,978 (2.89x) | 64 | 46 | 712,784 | 5,534 | 144,936 / 0 | 46 | 1,681 | 26.7 / 27.3 / 35.3 | 8 | 6 |
| 2 | 11 | 178,936 (3.06x) | 88 | 44 | 280,832 | 2,994 | 104,937 / 0 | 230 | 4,958 | 26.0 / 26.7 / 37.9 | 0 | 8 |
| 3 | 10 | 180,442 (3.09x) | 80 | 57 | 785,840 | 5,616 | 161,172 / 0 | 100 | 1,566 | 26.2 / 26.7 / 38.3 | 0 | 8 |
| 4 | 9 | 143,996 (2.46x) | 72 | 65 | 902,512 | 385 | 183,027 / 0 | 39 | 1,255 | 26.0 / 26.5 / 34.6 | 0 | 7 |
| 5 | 8 | 152,334 (2.61x) | 64 | 51 | 638,032 | 1,454 | 144,561 / 0 | 78 | 1,305 | 26.5 / 26.7 / 34.0 | 0 | 6 |
| 6 | 11 | 151,140 (2.59x) | 88 | 60 | 585,600 | 1,127 | 151,758 / 0 | 130 | 1,168 | 25.7 / 26.5 / 32.0 | 0 | 6 |
| 7 | 9 | 157,795 (2.70x) | 72 | 55 | 529,472 | 5,266 | 154,557 / 0 | 117 | 1,465 | 26.2 / 26.7 / 37.9 | 0 | 5 |
| 8 | 9 | 166,142 (2.84x) | 72 | 56 | 751,552 | 4,704 | 164,523 / 0 | 69 | 1,283 | 26.5 / 26.7 / 36.8 | 0 | 7 |

Across the eight: 600 returns, 434 restores, 5,186,624 tokens restored, 27,080 host drops, 1,209,471 verify checks and **0 failed**, 0
tier failures, 0 engine error lines, 0 decode-stream errors or short replies, swap-out 8 MiB (segment 1) and 0 elsewhere. The 1% worst
copy batch took 1.2 to 5.0 s (copy_ms_max counts waiting behind compute, it is not transfer time). Decode p99 here (32 to 38 ms) has no
tier-off segment at this scale beside it, so it says nothing about the +6 ms p99 seen in the full-size B D D B.

## What went wrong on the way, and what it changed

- **Intended against actual size.** Conversations were sized by characters (3.9 per token) and came out 0 to 35% off in tokens: the
  primes of segments 1 to 3 were 23,158 to 27,274 tokens for intended 21,052 to 23,477 and so on, working sets 168,978, 178,936 and
  180,442 tokens (2.9x to 3.1x the pool) against 2.6x to 2.75x intended. In segment 4 one conversation came out at 39,552 tokens, above the
  32,768 context: the engine refused it (HTTP 400) and the segment stopped, a harness defect, not an engine fault. After that conversations
  are sized with the server's own tokenizer (rescaled to within 2%, capped at 24,300 tokens). In segment 4 the rescaling did not converge for several
  conversations (up to a third under the target: 23,992 intended, 15,982 tokenized), because the text slice moved with its length; fixed for
  segments 5 to 8, where all but one conversation (segment 6: 8,011 intended, 9,298 tokenized) came within 2%. Segment 4 ran at 2.46x the pool. Segments 1 to 3 stand: the sizes are in their request logs and all prompts are within the context.
- **Scorer fragility.** The model often continues a reply with its own next turn or a special token. A whole-completion scorer judged a
  correct answer (value followed by 'beginend', or by a quoted question) wrong, stopping early attempts of segment 1; the run no
  longer stops on a recall verdict. Offline, the answer is cut at the first role marker or special token and scored right, near, wrong or
  invalid. The two rules disagree on 20 of 64 returns in segment 1, 10 of 88 in segment 2, 6 of 80, 3 of 72, 7 of 64, 12 of 88, 17 of 72
  and 6 of 72 in segments 3 to 8: the verdict of a return depends on how the text is cut about one time in seven (81 of 600). Reply identity between two
  returns of the same prompt is not usable either: 28 of 33 prompts returned twice or three times in segment 2 gave different text somewhere in the
  384 tokens, also when every return was cold, as two returns and the decode stream run together (batch composition) at the shipped power.
- **Non-right returns: 9 of 600, three cases, none specific to a restore.** Segment 2: conversation 3, requests 24, 58 and 93 (cached 0,
  0 and 4,096 of 25,122 tokens), the model answers '2026' for a setting of 26 each time; conversation 0, requests 33, 61 and 92 (cached 0,
  0 and 16,384 of 16,781), the model answers the right value and then quotes a log line holding other planted-looking numbers each time.
  Segment 3: conversation 9, requests 30, 52 and 82 (cached 0, 16,384 and 16,384 of 18,063), the model answers the right value and goes on
  with the next question. Same text cold and restored. The three cases are in plan item RSC32.

## What is kept

The raw completion text (first 4,000 characters) of every return, the sizing and the per-request counters are in each segment's
run folder in the work root (`requests.jsonl`, `sizing.jsonl`, `summary.jsonl`, `snapshots.jsonl`). These runs are not run-record rows, so
there are no run-record ids for them. The three aborted starts of segment 1 and the aborted start of segment 4 are kept beside them.

## Limits

Scaled (a 58K-token pool and an 8 GiB tier, not 60 GiB pinned); verify was on, so restore latency includes it; one engine build, which is
not the composition to be promoted; recall is the correctness check (replies are not bit-identical across runs); the decode-tail question
of the full-size B D D B is not answered here.
