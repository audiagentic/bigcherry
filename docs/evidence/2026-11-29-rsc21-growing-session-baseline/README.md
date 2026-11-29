# RSC21: growing conversation on tp3-long-q8 at 524288, baseline and idle expiry

Date 2026-11-29. Release bc-radiance 2030.11.1 through its `bc-serve`, stock power, three cards, `gpu` lease.
Config: the release's `qwen27b-tp3-long-q8` native file with `max-model-len` 262144 → 524288, the port changed and the
power profile set to stock. Nothing else changed. The idle arms add only `prefix-cache-ttl`.

## Baseline

Upstream `scripts/agentreplay.py` from engine v2.3.0, unchanged: `--parents 1 --system 20000 --turn 2000,2000
--sub-every 0 --reply 512 --context 520000`. `wrap.py.txt` imports it and also records each reply's `usage`, `timings`
and the server's counters. The client sends text to `/v1/completions`; it is not the owner's client format.

- 164 turns, 22,037 → 520,552 prompt tokens in 25.4 min. Each turn grows by about 3.0K (2K of new text plus a 512
  reply), so the run has fewer turns than 2K steps would give.
- No turn re-prefilled the whole history; 98.7% of prompt tokens came from the cache. No preemptions, block evictions
  or expiries. KV capacity 938,960 tokens (1.79 conversations of 524288), 64% used at the end.
- First turn (22K, cold) 8.9 s to the first token.

| prompt size | turns | recomputed (median) | first token s (median / max) | prefill tok/s | decode tok/s | turn wall s |
|---|---|---|---|---|---|---|
| 20K-64K | 14 | 2,912 | 1.51 / 2.52 | 2,009 | 143 | 5.1 |
| 64K-128K | 21 | 2,835 | 1.94 / 4.85 | 1,651 | 125 | 6.0 |
| 128K-256K | 44 | 2,774 | 2.49 / 4.94 | 1,178 | 97 | 8.2 |
| 256K-384K | 42 | 3,092 | 3.53 / 7.91 | 905 | 79 | 10.3 |
| 384K-512K | 42 | 3,010 | 4.48 / 10.50 | 699 | 66 | 12.4 |

Medians per turn; the first turn is excluded. The tokens recomputed per turn stay flat. The wait grows because each
recomputed token takes about three times as long near 512K as under 64K. The cause of that is not profiled yet.
Draft acceptance was 0.69-0.78 (band medians).

### What each turn recomputed

534,903 tokens after the first turn (prompt minus cached; equal to the engine's prefill counter):

| part | tokens | note |
|---|---|---|
| new text | 415,059 | median 2,216 a turn |
| previous reply | 83,456 | all 512, every turn: the cached count never passed the previous prompt's end. Engine guide, metrics table: decode writes no snapshot |
| resume shortfall | 36,388 | previous prompt end minus cached: under 64 tokens on 114 turns, 64-1,023 on 45, 1,024 or more on 4 (worst 3,200). Where each resume point fell is not explained further |

Linear checkpoints written 241; checkpoint evictions 213 by retention, 0 by a full store.

### Drafter window refill

The startup log says a cache hit ends 2,048 tokens before the prompt's end so the drafter's window is recomputed. By
the engine guide (§4.6) that only matters when the hit would otherwise recompute less. Here every turn appended at
least 2,274 tokens (median 2,728) and `draft_refills_total` stayed 0. So `checkpoint-draft-window` has nothing to
save in this shape; it can only matter for turns that append fewer than about 2,048 tokens, and its A/B should use
those.

## Idle expiry

The engine default `prefix-cache-ttl` is 3600 s and the config does not set it. `probe.py.txt`: one conversation of
about 60K, turns of about 2K, with a 5 s pause and then a 100 s pause.

| arm | after the 5 s pause: cached / prompt | after the 100 s pause: cached / prompt | first token after the 100 s pause |
|---|---|---|---|
| `prefix-cache-ttl: 60` | 60,608 / 62,799 | **0** / 67,521 (3,933 blocks and 17 checkpoints expired) | 30.6 s |
| `prefix-cache-ttl: 0` | 60,608 / 62,799 | 62,784 / 67,521 (nothing expired) | 2.6 s |

The `ttl 0` arm then ran 10 unrelated prompts of 106K-235K tokens (1.44M in all, into a pool of 939K). The paused
conversation's next turn reused **0** of 72,571 tokens (33 s to the first token), so `ttl 0` does not pin a
conversation. By then the server had evicted 54,947 cache blocks and 310 checkpoints (307 by retention, 3 because the
store was full), with no preemption. Which of the two losses ended the reuse was not isolated. The turn after it
reused its history again.

This confirms the mechanism with short times. No hour-long or overnight pause was run.

## Limits

One run per arm; timings are not a mirrored comparison. One conversation and no subagents. Synthetic text, so the draft
acceptance and reply content are not those of real work. Positions past 262,144 are outside the model's training
context and answer quality there was not measured. All servers stopped cleanly and power settings were unchanged.

## Files

`summary.json` (per-turn and per-probe rows), `run.sh.txt`, `idle.sh.txt`, `wrap.py.txt`, `probe.py.txt`,
`analyze.py.txt`.
