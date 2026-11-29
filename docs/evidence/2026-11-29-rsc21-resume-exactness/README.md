# RSC21: resumed against cold replies, and reuse into the previous reply

Date 2026-11-29. `qwen27b-tp3-long-q8` as in `../2026-11-29-rsc21-growing-session-baseline` (524288, stock power), on
bc-radiance 2030.12.0, three cards, `gpu` lease, idle server. All servers stopped cleanly; power settings unchanged.

## 1. Resumed against cold

`exact.py.txt`: one fixed history of repository text, grown by 200-1,000 tokens a request, with no model replies in it,
so every arm sends the same prompts. Greedy, 128 reply ids. **Resumed**: the prompts in order, each reusing the cache.
**Cold**: `/reset_prefix_cache` before each prompt (0 cached on each). "Flag" is `checkpoint-draft-window: true`.

Replies identical between resumed and cold:

| config | length | flag off | flag on |
|---|---|---|---|
| `prefix-resume: nearest` (shipped) | 23K-41K, 24 requests | 14/24 | 13/24 |
| `prefix-resume: nearest` | 276K-280K, cold at requests 3 and 6 | 2/2 | 2/2 |
| `prefix-resume: exact` | 23K-41K | 13/24 | 14/24 |
| `exact`, `num-speculative-tokens: 0` | 23K-41K | 15/24 | not run |

- Cold repeats exactly (24/24 in every arm where it was repeated), and cold with the flag equals cold without it (24/24
  under both resume modes, 2/2 long). The flag changes nothing cold.
- Under `nearest`, a resumed greedy reply already differs from cold without the flag, about as often as with it (the
  first differing id is the 6th to 106th of the reply). There is no sign that the flag adds divergence of its own. This
  does not prove that the restored drafter window is bit-exact.
- With the flag, hits resume deeper than without it, and resumed replies with and without the flag differ from each
  other on 9/24 requests (nearest). At 276K they differ at requests 2 and 5, which have no cold run: thin evidence.
- **`prefix-resume: exact` did not give resumed = cold here**, although the engine guide says a hit then answers
  bit-identically to a cold run on an idle server. The startup log confirms the mode and hits resumed on multiples of
  2,048. With speculation off it still differs on 9/24, so drafting after a resume is not the cause. The cause was not
  isolated further.

Minimal reproduction of the last point: engine v2.3.0, the 27B IQ8R container at TP3, `kv-cache-dtype: bf16_i8`,
`prefix-resume: exact`, `num-speculative-tokens: 0`, the other settings of this config. Reset the prefix cache; send 24
`/v1/completions` prompts, each the previous one plus 200-1,000 tokens (23K → 41K), `temperature: 0`, 128 tokens,
`return_token_ids`; then send each again right after a reset and compare the ids. Not filed upstream.

## 2. Can the previous reply be reused? (token continuity)

A cache of what was decoded can only serve the next turn if the next turn's rendered prompt repeats the reply's token
ids. `continuity.py.txt` sends each case through `/v1/messages`. That endpoint returns no ids, so the same turn is also
sent, cache reset, to `/v1/chat/completions` in the shape the engine's own conversion builds, with `return_token_ids`,
and both turns are rendered by the engine's `/tokenize`. On all nine cases the two paths gave the same parsed reply, and
the rendered token counts equalled the reply's usage and `count_tokens`.

| case | reply ids | repeated at the start of the next prompt | first difference |
|---|---|---|---|
| text answer | 305 | 305 | none |
| text answer, thinking off | 50 | 50 | none |
| Edit call with boolean and integer arguments | 322 | 322 | none |
| length cut inside thinking | 60 | 60 | none |
| stop string | 44 | 41 | the 3 stop-string ids are not sent back |
| thinking + file write (budget 256) | 810 | 256 | forced end of thinking |
| file write, forced tool (budget 256) | 812 | 256 | forced end of thinking |
| length cut in answer (budget 64) | 220 | 64 | forced end of thinking |
| length cut in file write (budget 128) | 330 | 128 | forced end of thinking |

- The two renders part only where the thinking budget **forced** the end of thinking, exactly at the budget. The model's
  stream then has no newline before `</think>` and its own whitespace after it; the template renders a newline, the tag
  and a blank line.
- After that tag and whitespace, every remaining reply id appears again in the same order (552/552, 554/554 including a
  file-write argument of about 60 lines, 154/154, 198/198). A prefix cache still ends at the first difference, so
  everything after a forced close would be recomputed.
- Replies whose thinking ended on its own repeated in full.
- This looks only at token ids. Keeping the reply's KV needs an engine change, which was not made. The last sampled token
  is normally not yet computed when a reply ends.

## Limits

One config and model. The continuity cases are one request each with a short history; how often the real client's
thinking budget forces a close is not known. A large file write whose thinking ended on its own, thinking without a
budget and images were not tried. This is not a quality measurement: it says replies differ, not that either is worse.

## Files

`summary.json` (comparisons, every request with its reply ids, the continuity cases), `exact.py.txt`,
`exactcmp.py.txt`, `ex.sh.txt`, `continuity.py.txt`.
