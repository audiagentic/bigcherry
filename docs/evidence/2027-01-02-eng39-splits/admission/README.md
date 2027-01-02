# Hy4.1 burst admission, prompt routing and solo drafting

2 January 2027 UTC. [ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
and [HY01](../../../planning/active/run-hy41/HY01.md). Private lab runs only.

## Results

For groups arriving together, keep the 1.8 ms idle window and the
128-row prompt threshold as the lab candidate. This gets all four
writers into the first step, restores the short Python answer missed
with the 25-row threshold and keeps single-client writing at 62.42
tokens/s. The wait favours the group at the expense of the earliest
client. The control remains useful for isolated requests.

Against the immediate control this raises four-client writing by
3.5% and eight-client writing by 3.1%. Single-stream writing and
long-prompt throughput stayed within 0.4%. The wider reduction
changed each prefill median by less than 0.5% versus the admission
trial. Keep the original collective settings. Neither 100 tokens/s
for general single-client writing nor 2,000 input tokens/s was reached.

Median aggregate tokens/s at one, four and eight clients. Each trial uses two proposals unless indicated.

| Setting | Run | Writing | Uncached prefill | Short answers |
| --- | ---: | ---: | ---: | ---: |
| Immediate admission | `sp2control` | 62.41 / 128.47 / 205.46 | 1642.99 / 1673.11 / 1681.12 | 20/20 |
| Wait up to 1.8 ms | `sp2idle` | 62.40 / 131.71 / 211.46 | 1642.82 / 1669.98 / 1684.23 | 20/20 |
| Wait, offload from 25 rows | `sp2short` | 62.28 / 132.90 / 212.05 | 1639.64 / 1673.96 / 1683.17 | 19/20 |
| Wait, offload from 128 rows | `sp2batch` | 62.42 / 132.94 / 211.80 | 1637.61 / 1674.09 / 1686.44 | 20/20 |
| Wait, wider reduction | `sp2wide` | 62.25 / 131.75 / 211.36 | 1643.53 / 1678.09 / 1687.85 | 20/20 |
| Wait, three proposals | `sp2depth3` | 62.62 / 131.69 / 211.46 | 1631.36 / 1669.29 / 1681.63 | 20/20 |
| 128 rows, 75 pins, two proposals | `sp2p2` | 62.29 / 132.93 / 211.62 | 1630.59 / 1668.50 / 1682.12 | 20/20 |
| 128 rows, 75 pins, four proposals | `sp2p4` | 55.24 / 132.95 / 211.64 | 1627.32 / 1670.41 / 1678.12 | 20/20 |

## Four-client first token

In the reference, the first one or two requests entered prefill while
the rest were still arriving. Each group used another step that mixed
decode with prefill. In the first two groups this step took 178 and
176 ms. The last three requests therefore saw about 305 ms instead of
the first request's 125 ms. In the third group the split was two and
two. After the scheduler waited up to 1.8 ms from the arrival of
the first waiting request on an idle engine, all four fit in one
prefill step in the admission trial. A running decoder never waits
for this setting.

The columns are medians across groups of the earliest, middle
(median within group) and latest server-reported first-token times in milliseconds.
The extra bursts use different prompts and eight output tokens.
See [per-group counters](arrivals.tsv) and [summaries](bursts.tsv).

| Run | Writing, 3 groups | Mixed groups | Bursts, 12 groups | Mixed groups | Eight writers, median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| sp2control | 126.4 / 303.8 / 303.9 | 3 | 123.1 / 185.7 / 250.0 | 12 | 397.151 |
| sp2idle | 204.5 / 204.7 / 204.9 | 0 | 181.7 / 181.8 / 181.9 | 0 | 288.633 |
| sp2short | 172.7 / 172.8 / 173.2 | 0 | 172.7 / 172.8 / 173.1 | 0 | 288.066 |
| sp2batch | 172.6 / 172.9 / 173.2 | 0 | 172.9 / 173.2 / 173.4 | 0 | 289.037 |
| sp2wide | 202.8 / 202.8 / 202.9 | 0 | 184.2 / 184.3 / 184.5 | 0 | 279.556 |
| sp2depth3 | 204.9 / 205.7 / 205.9 | 0 | 182.6 / 183.0 / 183.2 | 1 | 286.124 |
| sp2p2 | 172.2 / 173.4 / 173.5 | 0 | 172.9 / 173.2 / 173.4 | 1 | 291.768 |
| sp2p4 | 173.0 / 173.0 / 173.1 | 0 | 172.7 / 173.0 / 173.3 | 1 | 292.727 |

Four writers present about 220 prompt rows together. The default
routes 25–256 rows through the three owners. A threshold of 128
sends this group to the 6900 XT for its cold experts while leaving
a 55-row single prompt on the owners. At eight writers the combined
prompt already exceeds 256 rows. In the 128-row trial the eight-writer
median fell from 397 to 289 ms compared with immediate admission.

The median sum of the two XTX expert streaming counters for a full
four-writer group was 2,631 MiB with immediate admission, 1,632 MiB
with the wait alone and zero with the wait and 128-row threshold.
The R9700 still streamed 17 MiB in the last case. These are counter
deltas over prompt and generation together, excluding other transfers
such as activations and collective traffic. The four-client decode
rate per client stayed near 34.5 tokens/s. The main improvement was
getting the group through the prompt together. In exchange, the
earliest client's median first token moved from 126 to 173 ms.

## DBlaze on the R9700

The writing counters below pool the three one-client trials.
The position percentages are accepted divided by reached at each
position. The pooled rate divides all 384 output tokens by the
total wall time of the three groups. The last three columns report
median per-client decode tokens/s for the writing trials and two extra
workloads. See [groups](groups.tsv), [positions](positions.tsv) and
[workloads](workloads.tsv).

| Run | Accepted / offered | Conditional % | ms/step | Pooled writing | Writer decode | Code | Copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sp2control | 181 / 402 | 58.71 / 53.39 | 29.713 | 59.8 | 65.98 | 77.75 | 98.03 |
| sp2idle | 181 / 402 | 58.71 / 53.39 | 29.743 | 59.78 | 65.93 | 77.74 | 98.12 |
| sp2short | 186 / 394 | 59.9 / 57.63 | 29.635 | 62.38 | 65.23 | 75.64 | 99.2 |
| sp2batch | 181 / 402 | 58.71 / 53.39 | 29.736 | 59.68 | 65.96 | 77.89 | 98.28 |
| sp2wide | 181 / 402 | 58.71 / 53.39 | 29.827 | 59.57 | 65.69 | 77.72 | 98.19 |
| sp2depth3 | 188 / 585 | 57.44 / 50.89 / 33.33 | 32.162 | 57.08 | 66.16 | 82.5 | 118.97 |
| sp2p2 | 181 / 402 | 58.71 / 53.39 | 29.796 | 59.56 | 65.88 | 77.95 | 97.9 |
| sp2p4 | 187 / 792 | 48.48 / 58.33 / 44.64 / 40.0 | 33.398 | 54.3 | 57.99 | 84.94 | 139.79 |

Three proposals reached 62.62 tokens/s on the median writing prompt,
but the slowest trial fell from 54.74 to 48.46 compared with the
128-row two-proposal trial. At 76 pins, only 19 of 195 proposal
cycles accepted a third token. The entire decode step, including
verification, grew from about 29.74 to 32.16 ms. Copying instead
reached 118.97 decode tokens/s at depth three. This workload has
much higher acceptance than writing.

Four proposals did not fit the original pin contract on this start.
The placement report for `sp2depth4` showed that only 3,115 of the
requested 3,116 experts could be pinned. The measuring engine rejected
the layout before serving and the launcher restored the clocks.
No throughput is assigned to that start. We lowered the number
**pinned**, from 76 to 75 per layer, for both depths in the final
comparison. This releases 41 pin commitments. Other experts can still
reside in the remaining space. The cache allocation stayed the same.

At the matched 75-pin setting four proposals raised accepted tokens
from 181 to 187 but needed 792 offers instead of 402. Saving three
steps (201 down to 198) could not cover the step increase from
29.80 to 33.40 ms. Median writing fell from 62.29 to 55.24 tokens/s.
Keep two for open-ended requests. The draft-depth control only applies
when a single lane is active, so simultaneous writers get most of their
benefit from admission and placement.

Longer drafts deserve a separate test for predictable work. At the
same 75-pin setting, code went from 77.95 to 84.94 decode tokens/s
and copying from 97.90 to 139.79. These figures exclude time to first
token. There is no automatic workload selector in this experiment.

## Where the step goes

Two instrumented starts used the reference placement and weights.
These are mean milliseconds per step on each rank. Ranks run concurrently.
Reductions include waiting for peers and publication includes waiting
for proposal IDs. The numbers are not additive across ranks. Timing
events add synchronisation overhead, so compare operators within a
profile. Use the ordinary runs for throughput.

| Phase | Rank | Attention | Expert GEMMs | All-reduce | Draft | Proposal exchange |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prompt | R9700 | 98.32 | 95.73 | 210.89 | 2.57 | 0.01 |
| prompt | XTX 1 | 1.57 | 164.46 | 225.71 | — | 3.36 |
| prompt | XTX 2 | 1.59 | 161.57 | 227.15 | — | 3.36 |
| solo | R9700 | 15.44 | 4.14 | 6.13 | 3.93 | 0.01 |
| solo | XTX 1 | 0.70 | 5.40 | 19.39 | — | 4.71 |
| solo | XTX 2 | 0.70 | 5.26 | 19.55 | — | 4.72 |
| four | R9700 | 15.31 | 4.59 | 6.58 | — | — |
| four | XTX 1 | 0.71 | 6.53 | 19.92 | — | — |
| four | XTX 2 | 0.71 | 6.41 | 20.13 | — | — |
| eight | R9700 | 16.18 | 6.33 | 10.53 | — | — |
| eight | XTX 1 | 0.70 | 10.35 | 23.32 | — | — |
| eight | XTX 2 | 0.71 | 10.24 | 23.56 | — | — |

We differenced cumulative timing tables within each phase, counting
one step per 41 routed up projections on each rank. The prompt trace
uses 32 steps from repeated single-client requests with a table every
four steps. The writing trace uses 96 steps per concurrency with a
table every 32 steps. See [categories](service.tsv) and
[operators and weights](operators.tsv). The expert-only device has
no independent TP rank in those tables.

In single-stream attention, the output and gate projections alone
cost 3.31 and 3.29 ms per step. The draft head accounts for 0.63 ms.
The peers spend about 4.7 ms waiting for proposals. Longer drafts
have to pay for extra verification with additional accepted tokens.
At eight clients, expert GEMMs cost about 10.3 ms on each XTX.
Prefill has 84 reductions per step. Time in these calls includes
arrival skew, so the full 211–227 ms cannot be attributed to wire
transfer or counted as recoverable time.

## Method

All trials use the [rebalanced solo layout](../verification/README.md)
and the same DBlaze V3 conversion. Rank zero (R9700) runs attention
and DFly2.1 with its full vocabulary head. Only one active lane may
draft. The other ranks are two XTXs. The model shares one 1,048,576
token INT8 cache with a 4 GiB host overlap tier. The Engram table
uses pinned RAM. The runs allocate that cache but do not fill it.

Expert banks have 160 / 176 / 176 entries per routed layer. The 6900 XT
takes 24 / 44 / 44 cold entries from those banks. Rank zero pins
76 hot experts per layer except in the final matched pair at 75. The queue pre-sums tiles of four routes
for up to 24 rows. All trials use the 2750 MHz XTX ceiling with zero
voltage offset. The launcher checks the clock settings, process model,
tuning selection, draft ownership and KV allocation. Every measured
start opens with eight serial and four simultaneous uncached retrievals.

[Writing](writing.tsv) uses temperature zero and 128 output tokens
per client. [Prefill](rates.tsv) uses 1,478 uncached input tokens
per client and ends at the first output. All rates are aggregate
tokens divided by group wall time, including prompt processing.
Each cell is the median of three trials in one server start.
Small differences between starts may be run variation.

[Lab instructions](../../../../tools/lab/hy41/projection/README.md)
describe the switches. The [manifest](manifest.json) includes the
tuning strings and hashes of retained run inputs and logs.
[Scores](scores.tsv) include actual allocations and placement,
[answers](answers.tsv) cover the short checks, and [queues](queues.tsv)
use the last cumulative sample per producer. Queue times span multiple
workloads and exclude the separate prompt path.

The pilot `sp2short` enabled all short prompt sizes with a boolean
setting. The final lab code expresses that trial as
`prompt_min_rows: 25`. It keeps 257 as the default. The intermediate
128-row trial and the reduction and depth trials use the new launcher
and architecture. The 128-row, 25-row, wider reduction and three-proposal trials
each change one setting against `sp2idle`. Both 75-pin trials keep the
128-row threshold. The wider reduction uses eight pieces from 524,288
elements and two below. The control uses four from 262,144 and one
below. We verified these settings in the engine log.

### Reproduction

Use the lab build at the revision containing this evidence over
BigCherry `44a175a007f118da029db6bdbfd2f0e35b08efbb` and Radiance
`9de96b5faed138c869a36611e8f269d229454c4c`. Apply the idle scheduler
patch and build with `--verification solo`. Use the procedure in the
[previous measurements](../verification/README.md) for device admission,
retrieval and expert placement. Start a new isolated server per setting
and use a fresh output folder. After the serial probes, run
`pool_probe.py OUT --clients 4 --total 32768 --cycle 0 --port PORT`,
then `quality.py OUT/quality.jsonl --port PORT`.

Run the following with the lab folder on the Python import path and
the server port and empty rates directory supplied as `port` and
`out` (a Path). The single-client writing trial numbers deliberately
match the earlier experiments.

```python
from free_clients import sample

for prefill in (False, True):
    for clients in (1, 4, 8):
        for trial in range(3):
            offset = 10 if clients == 1 and not prefill else 0
            sample(out, port, clients, trial + offset, prefill)
```

Finish with `draft_workload.py OUT --port PORT`, then
`free_clients.py BURST --burst --port PORT` in a new directory.
Use `draft_report.py --first-single-trial 10 OUT` for decode and
`draft_positions.py OUT N` for conditional acceptance.

For the 128-row candidate start with private copies of the lab
[layout](../../../../tools/lab/hy41/hy41-shared.yaml) and
[expert settings](../../../../tools/lab/hy41/target.json). Insert
`libhyfast_gfx11` after `libhyfour`. Select the clock ceiling via
external power settings. Set `num-speculative-tokens` to 2,
`draft-max-lanes` to 1 and `draft-hybrid` to `'off'`. Use the
following overrides in the expert settings. The baseline uses the
same placement with the last two keys omitted.

```json
{
  "experts_per_rank": [160, 176, 176],
  "cold_experts_per_layer": [24, 44, 44],
  "owner_pinned_per_layer": 76,
  "idle_batch_us": 1800,
  "prompt_min_rows": 128
}
```

## Checks and limits

Before serving the longer drafts, the three tensor ranks passed
512 repeated proposal exchanges each at 96 and 128 bytes. The native
settings fixture passed, along with 43 focused Python tests and
12 subtests. The [manifest](manifest.json) records both profile starts
and the eight uninstrumented starts. All 96 measured retrievals
passed, clocks were restored and no GPU fault was observed.

The 25-row pilot returned `lueb` instead of `lue` for the Python
slice case. The 128-row candidate passed all 20 short checks. The
candidate and the immediate control gave identical single-stream
writing hashes for all three prompts. Coalescing changes batch
geometry, and concurrent writing replies can diverge even at
temperature zero. Only two of the 36 concurrent writing replies matched the immediate
control byte for byte. See [groups](groups.tsv).
These are performance trials with limited answer checks. They do
not establish equivalent model quality, sustained throughput with
a full cache or release qualification.
