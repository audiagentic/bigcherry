# DBlaze proposal and verification widths on Hy4.1

2 January 2027. Private [ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
screen on the [ordered Engram and paired draft layout](../kernels/README.md).
Keep fixed depth two as the reference for normal writing. The longer
windows pay off on repetitive text. There is no release qualification.

## Method

Use the [lab procedure](../../../../tools/lab/hy41/verify/README.md)
and DBlaze V3 conversion. Rank zero on the R9700 owns attention and
the shared 1,048,576-token INT8 KV pool. The two XTXs split the draft
vocabulary, the RX 6900 XT holds the 20/46/46 cold expert banks and
Engram stays in pinned RAM. Keep the host cache at 4 GiB and the XTX
limits at 2,750 MHz with zero voltage offset. The harness checked
the settings and their restoration. Each arm took both exclusive
leases and used a fresh engine. No production profile changed.

Each arm used eight 2,048-token serial key retrievals and four
concurrent 8,186-token retrievals, 20 short checks and three trials per
concurrency and workload. Temperature zero. Drafting is gated to one
active decoder, so 4/8-client groups can draft on the tail. The long
context pool was allocated but the prompts did not fill it.

Fixed depths 2–7 ran in ascending order. The initial stock depth-one
start was rejected before measurement because the query needs two
rows. The lab adapter stages the anchor and a masked row but projects
only the anchor. Its start log and position accounting confirm one
proposal. It ran after depth seven. The other fixed-width runs use
the preceding lab binary. The depth-two control reproduced the earlier
59.78 tokens/s single-writer result within 1%.

Native 7 uses Radiance's adaptive verification window under a full
seven-row proposal. Short allows switching to a two-row proposal
on the same step budget. The percentage rows use the lab prefix
cost rule, with the number indicating the maximum proposal length.
12% 7 and 12% 7 short use identical runtime binaries. Only the second
enables the short pass. The four-row trial is exploratory and changes
the price as well as the ceiling.

## Writing and prefill

Median aggregate tokens/s at 1 / 4 / 8 clients. Writing counts 128
output tokens per client over wall time including the prompt. Prefill
counts 1,478 prompt tokens per client through the first output token.
The last two columns show the main single-writer trials only.

| Policy | Writing | Prefill | Accepted / offered | ms/step |
|---|---:|---:|---:|---:|
| 1 | 49.2 / 127.61 / 205.27 | 1555.94 / 1686.47 / 1693.41 | 128 / 255 | 29.702 |
| 2 | 59.69 / 128.62 / 205.84 | 1609.76 / 1679.26 / 1689.65 | 182 / 398 | 30.994 |
| 3 | 52.25 / 127.78 / 204.93 | 1559.36 / 1688.3 / 1696.46 | 180 / 606 | 33.893 |
| 4 | 52.35 / 128.01 / 205.58 | 1556.05 / 1689.61 / 1696.25 | 191 / 776 | 35.185 |
| 5 | 48.41 / 127.87 / 204.29 | 1594.0 / 1685.06 / 1695.17 | 185 / 985 | 38.287 |
| 6 | 48.8 / 127.7 / 204.47 | 1560.02 / 1684.26 / 1693.3 | 191 / 1146 | 40.085 |
| 7 | 45.73 / 127.27 / 205.33 | 1571.17 / 1684.12 / 1693.49 | 190 / 1344 | 42.239 |
| Native 7 | 50.04 / 127.59 / 204.23 | 1563.44 / 1684.46 / 1708.79 | 183 / 678 | 35.892 |
| Native 7 short | 54.31 / 127.62 / 206.96 | 1572.39 / 1684.49 / 1693.08 | 182 / 604 | 33.373 |
| 12% 7 | 53.54 / 127.57 / 206.9 | 1602.78 / 1683.59 / 1695.28 | 180 / 487 | 34.226 |
| 12% 7 short | 56.5 / 127.44 / 206.59 | 1573.53 / 1683.31 / 1687.55 | 180 / 487 | 32.474 |
| 10% 4 short | 54.7 / 127.62 / 203.77 | 1561.8 / 1683.26 / 1697.63 | 183 / 502 | 32.254 |

## Position counts

Accepted / reached, pooled over the three main writing groups. At
fixed depth a proposal reaches the next position only if every earlier
position matched. Adaptive verification can stop earlier. A blank
denominator is no observation. An apparent 100% at position seven
on three reaches says very little.

| Policy | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128/255 | — | — | — | — | — | — |
| 2 | 123/198 | 59/123 | — | — | — | — | — |
| 3 | 103/202 | 55/103 | 22/55 | — | — | — | — |
| 4 | 100/194 | 58/100 | 23/58 | 10/23 | — | — | — |
| 5 | 103/197 | 52/103 | 18/52 | 9/18 | 3/9 | — | — |
| 6 | 102/191 | 57/102 | 17/57 | 9/17 | 3/9 | 3/3 | — |
| 7 | 102/192 | 55/102 | 16/55 | 8/16 | 3/8 | 3/3 | 3/3 |
| Native 7 | 101/199 | 61/101 | 10/28 | 6/10 | 3/6 | 2/3 | — |
| Native 7 short | 101/200 | 61/101 | 9/25 | 6/9 | 3/6 | 2/3 | — |
| 12% 7 | 107/203 | 54/94 | 9/29 | 7/9 | 3/6 | — | — |
| 12% 7 short | 107/203 | 54/94 | 9/29 | 7/9 | 3/6 | — | — |
| 10% 4 short | 110/199 | 55/104 | 12/30 | 6/11 | — | — | — |

## Other prompts

Median single-request decode tokens/s **after** the first token on
three separate, rotated sets of writing, arithmetic, Python and
verbatim-copy prompts. These are different from the throughput trials.

| Policy | Writing | Maths | Python | Copy |
|---|---:|---:|---:|---:|
| 1 | 54.05 | 61.45 | 60.3 | 64.53 |
| 2 | 59.17 | 76.08 | 76.17 | 93.61 |
| 3 | 56.06 | 84.46 | 79.4 | 111.77 |
| 4 | 55.34 | 87.46 | 76.27 | 125.64 |
| 5 | 51.53 | 78.55 | 70.82 | 134.24 |
| 6 | 49.77 | 74.2 | 75.49 | 145.63 |
| 7 | 47.13 | 77.46 | 67.02 | 161.95 |
| Native 7 | 53.79 | 77.13 | 67.76 | 138.64 |
| Native 7 short | 57.08 | 78.59 | 70.44 | 138.87 |
| 12% 7 | 54.02 | 76.11 | 75.01 | 126.2 |
| 12% 7 short | 57.06 | 76.58 | 75.41 | 127.16 |
| 10% 4 short | 58.32 | 78.24 | 80.29 | 121.78 |

## Decision

Use depth two for the general writing baseline. The 198 decode steps at
depth two averaged 30.994 ms. Depth seven needed 192 steps at 42.239 ms.
The extra five positions produced only eight more accepted tokens across
the three requests. Position seven was accepted every time it was reached,
but that happened only three times in 192 steps. The rate at which a
position is reached matters as much as its conditional accuracy.

At a 12% row price the seven-row proposal and its short alternative
give the cleanest comparison. The engine, architecture plugin and server
are byte-identical between those starts. The three single-writer output
digests match pairwise. Each arm verified 28, 116, 26, 16 and 17 times
at widths one through five, with no wider steps. Avoiding unnecessary
draft work cut the mean from 34.226 to 32.474 ms/step and raised the
median from 53.54 to 56.50 tokens/s (+5.5%). Native window pricing also
benefited from the short proposal. No change to the target comparison
or its acceptance criterion was needed.

The copy trials rewarded deep prediction. Their 161.95 tokens/s at depth
seven measure predictable continuations after the first token. They do
not establish 100 tokens/s for general writing. No prefill median reached
2,000 tokens/s. Three trials per cell and one start per policy cannot
resolve the small differences between the concurrent runs.

The four-row cap with a 10% price reached 80.29 tokens/s on Python
after the first token, a small lead over fixed depth three (79.40).
Its main writing median of 54.70 is below the seven-row short policy.
This comparison changes two parameters together and cannot isolate
either effect. No adaptive arm displaced depth two on the main trial.

## Validation and limits

The 12 measured starts passed all 144 retrieval checks. Each scored
19/20 short answers. Python slicing returned `lueb` where the expected
answer was `lue`, the same miss seen without drafting. The single-writer
digests can change between fixed and adaptive runs. The comparison of
the two 12% variants does not imply text equivalence across policies.
The runs had no GPU fault and every final clock and voltage setting
matched its initial value. Keep this work in the lab.

Two attempts are excluded. The stock one-token start refused the shape.
An early custom-price attempt did not propagate the shell setting to
the serving child. The harness stopped it on the missing activation
message. The measured starts require explicit activation in the log.
The native short run's outer script reported a shell error after the
completed measurements, clean server exit and power restoration because
the launcher was edited during that run. Its saved results were checked
again independently.

The experimental engines were built incrementally from the lab base.
The host checks replayed the architecture patches against clean inputs,
compared the pricing rule with exhaustive width selection over 5,000
inputs, exercised the linked scheduler and ran 37 Python tests.
The manifest gives the base revision and measured file digests.

## Data

- [Scores](scores.tsv), [individual rates](rates.tsv) and
  [group counters](groups.tsv) link each trial to its configured depth.
  Reference matches compare against the depth-two writing outputs.
- [Single-writer responses](writing.tsv) give the digest and counters
  per trial. [Adaptive widths](widths.tsv) are per-trial histogram deltas.
- [Position counts](positions.tsv) come from engine statistics. The
  stats and response counters occasionally straddle a final callback.
  The difference is retained per task without assigning it to a position.
- [Other workloads](workloads.tsv), [short answers](answers.tsv),
  [provenance](manifest.json) and [checksums](SHA256SUMS).
