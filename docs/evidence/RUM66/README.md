# Glimmer under concurrent load on Radiance 2.12

## What changed

With automatic interleaving, the scheduler budgets decode time after a shared prefill chunk as a fraction of the measured chunk time. The default fell from 1 to 0.25 in 2.12. A shorter interval admits waiting prompts sooner. More streams then decode together. The last first token can arrive earlier even while the average request takes longer to finish.

The two-card profile runs on two XTX cards. The three-card profile adds the R9700. The control was the installed 2110.13.0 runtime. The candidate was the stock 2.12 build used in [RUM64](../RUM64/README.md), before release packaging. The release installer was verified separately. Power was stock. Each launch had a GPU lease. Host compilation could run concurrently, so small differences need confirmation.

## Decision

Restore `prefill-interleave: "auto:1"` on both Glimmer layouts. Keep the existing batch sizes and exchange settings. The 8,192-token experiment increased mean burst completion time to 8.12 s, compared with 6.48–6.58 s on the previous release.

On two cards the four running replies finished in 15.7–18.7 s with the restored setting, compared with 30.3–30.6 s at the new default. The arriving prompt took 2.9–4.3 s longer to produce its first token. Eight-request throughput fell from 282–304 to 268–269 tokens/s against the 2.12 default. The 2.11 control gave 276 tokens/s.

On three cards the same setting brought mean burst completion from 7.70 to 6.71 s and halved mean completion time for the four running replies. The p95 burst gap fell from 108 to 73 ms. This is a partial recovery. The previous release delivered 47 ms. B3 and A3 are single launches, so they do not establish the full spread.

## Method

Each burst used two rounds of eight simultaneous chat requests. Run `bigcherry stream-bench` with `--streams 1,8 --prompt-tokens 900 --max-tokens 256 --reps 2 --temperature 0 --seed 7`. The figures average the two rounds. The gaps are between text events, each of which may contain multiple tokens. Completion time is measured per request, then averaged. Throughput divides all generated tokens by the time from the first request to the last response.

For the separate mixed test, four greedy completions requested 1,400 tokens each. Two seconds after all four produced text, a cold 34,605-token prompt requested one token. The gap sample includes consecutive output events of the four running replies whose interval overlaps the cold prefill. A reply that finishes early contributes no further gaps. Read the maximum alongside p95. For example, the 2.12 two-card maximum still exceeds a second at either setting.

## Reading the runs

The three-card release comparison ran old1, new1, new2, old2. A1 and A2 use the two-card 2.12 default. B1 and B2 change only interleaving to `auto:1`. Their run order was A1, B1, B2, A2. A3 and B3 make the same comparison on three cards in reverse order. B4 adds eight exchange pieces, block verification, an 8,192-token batch and checkpoint interval, and a 2,048-token busy chunk.

B4 admitted all eight prompts before any stream finished. Its two burst rounds each used 40 pure decode steps and one mixed step, with 36–41 text events per stream. Pure decode averaged 100.5 and 100.0 ms per step. The roughly 106 ms median event gap is consistent with one wide step per event. The logs do not show two groups alternating between successive steps.

## Burst measurements

| Run | Cards | Share | p50 gap ms | p95 gap ms | Mean first token s | Mean completion s | Total tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP2 control | 2 | 1 | 38.93 | 43.48 | 4.05 | 6.01 | 276.33 |
| A1 | 2 | 0.25 | 85.49 | 87.11 | 2.97 | 6.43 | 304.01 |
| B1 | 2 | 1 | 40.76 | 46.34 | 4.24 | 6.19 | 268.47 |
| B2 | 2 | 1 | 37.32 | 46.94 | 4.28 | 6.11 | 268.52 |
| A2 | 2 | 0.25 | 85.83 | 95.10 | 3.44 | 6.90 | 282.20 |
| old1 | 3 | 1 | 46.18 | 46.83 | 4.36 | 6.48 | 252.12 |
| new1 | 3 | 0.25 | 100.18 | 103.28 | 3.41 | 7.23 | 269.25 |
| new2 | 3 | 0.25 | 102.37 | 103.67 | 3.17 | 7.30 | 267.37 |
| old2 | 3 | 1 | 45.96 | 47.32 | 4.47 | 6.58 | 247.80 |
| B3 | 3 | 1 | 42.33 | 72.84 | 4.41 | 6.71 | 241.20 |
| A3 | 3 | 0.25 | 102.13 | 107.97 | 3.59 | 7.70 | 252.09 |
| B4 | 3 | 1 | 105.67 | 107.56 | 4.32 | 8.12 | 247.44 |

## Long prompt joining four replies

| Run | p50 gap ms | p95 gap ms | Max gap ms | Long first token s | Running completion s | Total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 38.19 | 1205.27 | 1276.15 | 26.61 | 30.63 | 152.08 |
| B1 | 37.74 | 85.82 | 1181.94 | 29.54 | 15.70 | 177.19 |
| B2 | 37.21 | 71.32 | 1188.52 | 30.94 | 18.68 | 169.63 |
| A2 | 38.41 | 1212.16 | 1283.37 | 26.69 | 30.30 | 155.70 |
| B3 | 44.56 | 106.83 | 1170.80 | 22.38 | 14.51 | 228.83 |
| A3 | 45.81 | 1217.76 | 1273.65 | 27.54 | 28.34 | 187.30 |
| B4 | 44.53 | 58.59 | 1263.86 | 22.40 | 15.24 | 228.52 |

[Run records](glimmer.json) include the input and result digests, per-round burst data and mixed-load measurements.
