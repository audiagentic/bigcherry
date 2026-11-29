# RSC21: Claude-style requests on /v1/messages and KV reuse

Date 2026-11-29. `qwen27b-tp3-long-q8` as in `../2026-11-29-rsc21-growing-session-baseline` (524288, stock power,
`gpu` lease). The owner's client is Claude (read as Claude Code) against the local `/v1/messages`. This is **not** a
capture of Claude Code: `msgs.py.txt` is a small client that sends Claude-style blocks.

What it sends: a system prompt of about 18K opening with a billing stamp whose `cch` value is random on every request;
one tool; four user queries, each followed by a loop of tool calls with results of about 150, 600 and 3,000 tokens; the
model's own `thinking` and `tool_use` blocks returned in the history; thinking budget 256. Replies are the model's, so
the arms do not hold identical text or the same number of requests.

## Card-free render (before the live runs)

`render.py.txt` renders the model file's own chat template with Python jinja2, which is not the engine's renderer. It
checks how much of what the server holds is still a prefix of the next request.

- `preserve_thinking` unset and true render the same: this template keeps earlier turns' reasoning unless told not to.
- false: at each new user message the previous tool loop's reasoning is removed, so the prefix ends where that loop began.
- A client that removes `thinking` blocks from the history loses the prefix from the previous reply onward.

## Live

Releases: unset and false on bc-radiance 2030.11.1, true on 2030.12.0 (engine source and release configs unchanged
between them; the configs here select stock power). Server settings were confirmed in the engine log for true and
false. `count_tokens` equalled the reply's prompt count on every request. The random billing stamp did not stop reuse.

At the three later new user messages:

| `preserve_thinking` | previous prompt not reused (tokens) | prompt growth (tokens) |
|---|---|---|
| unset (shipped) | 2,541 / 3,242 / 4,012 | +357 / +322 / +793 |
| true | 2,440 / 3,309 / 2,195 | +351 / +354 / +352 |
| false | 7,428 / 4,642 / 4,666 | -365 / -688 / -120 |

Unset behaves like true: the loss at a new user message is the same size as at any other small turn (below), and the
prompt grows. With false the prompt shrinks, because earlier reasoning is taken out, and the first new user message
falls back to 16,384 tokens, below where its previous loop started. The shipped config needs no change for this.

## Small turns

Turns that append fewer than about 2,048 tokens recompute far more than they append:

| arm | such turns | recomputed per turn: min / median / max |
|---|---|---|
| unset | 9 | 2,058 / 3,353 / 4,805 |
| true | 10 | 2,358 / 3,293 / 5,236 |
| false | 11 | 2,360 / 3,809 / 7,063 |

On most of them `draft_refill_tokens_total` rose: the engine ends the cache hit a drafter window (2,048) before the
prompt's end and then resumes at an earlier 4,096-token checkpoint. Turns that appended about 3,000 tokens or more
triggered no refill; in the unset and true arms they then reused all but 29-212 tokens of the previous prompt. This is
the case in which `checkpoint-draft-window` can help; its comparison is separate.

A fourth arm removed `thinking` blocks from the history (unset). Under these short loops the refill reached back
further than the removed text, so the live run does not show the loss that the render predicts.

## Limits

One run per arm. Not a Claude Code capture: its real prompt, tool set, thinking sizes and history trimming can differ.
Timings are not compared.

## Files

`summary.json` (every request, and the render rows in characters), `msgs.py.txt`, `render.py.txt`, `client.sh.txt`.
