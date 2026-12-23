# How much could a perfect expert placement gain on Flash-Next with four cards? (RUM57, step 0)

No cards were used. Result: a gain is possible, so RUM57 stays open. In decode it is at most about 1 percent of a step. In reading
prose and other languages it may be large, but a start from learned placement gets nearly all of it. Live moves add
something only when the traffic changes to a kind the server has not learned.

## Method

- Routes: the 2 s route counts of one recorded `flashnext-4gpu` run (code, prose, other languages, coding agent; two halves with
  different prompts), and that layout's owner map.
- Decode cost: mean helper GPU time by number of routes, from the raw lane trace of 2026-12-17 (about 15,000 requests, 4 rows of
  10 experts). Check: the slowest helper of a layer step is 141.0 us in the trace and 140.3 us by these curves.
- For each window the expected time of the slowest helper is summed over the 45 layers that have helpers. Placements compared: the
  shipped list, the learned list, the best map for that window known in advance, and the map of the window before it.
- "Best" and "live" swap experts between helpers only and keep each helper's number of experts. Moves are free and instant.

## Decode, one stream (4 rows; a whole step is about 19.4 ms)

| Traffic (half B) | Shipped list, ms | Learned from mixed traffic | Best map |
|---|---|---|---|
| Code | 5.43 | 5.40 | 5.39 |
| Agent | 5.34 | 5.32 | 5.32 |
| Prose | 5.35 | 5.25 | 5.23 |
| Other languages | 5.28 | 5.26 | 5.24 |

Over 42 windows of 10 s the best map gains 0.05 ms on average and 0.18 ms at most. Even an equal split of each layer between the two
XTX cards takes 5.46 ms, so the time is the helpers' cost per request, not where the experts are. The card test of learned
placement agrees: 0.0 to 0.3 ms, leaving out one slow control run.

## Reading a prompt (2048-row chunk; a whole chunk is about 610 ms at 3,370 tok/s)

| Start placement | Code | Agent | Prose | Other languages |
|---|---|---|---|---|
| Shipped list, ms | 136 | 128 | 239 | 215 |
| Learned from code only | 126 | 125 | 229 | 194 |
| Learned from mixed traffic | 128 | 123 | 124 | 130 |
| Live moves, 10 s late | 126 | 123 | 122 | 140 |

On the shipped list the RX 6900 XT holds about 9 percent of the prose routes and is the slowest helper. Moving them away would save about
110 ms a chunk, up to 18 percent of prompt time.

## Limits

- The prompt table uses the published time per route of 2026-12-16 (release 2090.25), before later kernel work on that card. It says
  where to look; it is not a measurement.
- The counts mix decode and prompt rows of the same traffic.
- The 32-row columns in `results.txt` rest on 43 trace requests a helper, taken at the start of a run. Do not quote them.
- "Best map, any card" also changes which experts the engine card holds. Its cost there is not counted, and live moves do not do it.

## Next

One card run: cold prompts of about 27K tokens of prose and of code, learned placement off and on, twice each. The earlier card
test used short prompts and could not see this. If prose does not get faster, the prompt table is wrong and live moves have no
measurable use on this layout.

Files: `headroom.py`, `headroom2.py`, `shift.py` (inputs in `recording/`, `learned/` and the three helper logs beside them), `results.txt`.
The recording is in `<work-root>/plan-review/rum57-a`.
