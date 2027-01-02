# DBlaze V3 with split Hy4.1 projections

Private [ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
screen on 2 January 2027. No installed model, release or production setting changed.

## What we measured

Use the [verified conversion](../../2027-01-02-hy41-drafting/README.md)
with the [two-token, one-active-lane setup](../drafting/README.md).
The serving process opened the separate model file. Each start checked
the file descriptor, tuning environment, model geometry, expert placement,
KV ownership and clock limits. Both XTX cards ran at a 2,750 MHz limit
with zero voltage offset. Previous power limits were checked again at exit.
The withdrawn grouped prompt kernel and the modified FP16 path stayed out.

All layouts kept the shared 1,048,576-position INT8 KV pool on the R9700,
Engram in host memory and 4,096 MiB of host overlap. Two XTXs split the
draft feed-forward and vocabulary projections. The RX 6900 XT ran 112
whole experts per routed layer in the same engine. These trials exercised
short requests with the full allocation. Full-cache pressure and recovery
remain untested.

* The original layout assigned 168/172/172 experts per layer to the
  three ranks and moved 20/46/46 of these to the fourth card.
* P16 assigned 176/168/168 with 18/47/47 on the fourth card. It split
  sliding gate and output projections 32/16/16 while keeping attention
  and KV on the R9700. Peer gates can run during local attention. Each
  peer still needs the expanded values for its columns before the output
  projection. Splitting disables fused expansion with gating.
* The placement control used the P16 expert assignment without the split.
  The projection weights affect available memory, so identical assignment
  does not imply equal residency.

Follow the [parent protocol](../README.md) with eight serial 2,048-token
and four simultaneous 8,186-token retrievals, then 20 short checks.
Writing is 128 generated tokens per client divided across the group's
wall time including prompt processing. Prefill measures 1,478 input
tokens per client to first token. Each cell is the median of three
uncached groups in aggregate tokens/s. When multiple clients remain
active, drafting is gated off. A few proposals can occur at the tail.

[Scores](scores.tsv) gives placement, memory and median throughput.
[Groups](groups.tsv) separates generation after first token and reports
draft acceptance and decode step time across the three groups. Output
matches compare 128-token replies against the original DBlaze start
at the same trial and client position. [Rates](rates.tsv) includes
all individual timings. In [traffic](traffic.tsv), streamed bytes
estimate demand and do not measure link bandwidth. [Answers](answers.tsv)
includes the top first token on each short check.
[Manifest](manifest.json) records input, runtime and log digests.
Per-directory hashes follow the [drafting convention](../drafting/README.md).

## Results

Rates in each cell are for 1 / 4 / 8 clients. Acceptance counts are
for the single-client writing prompts. Controls kept the same draft
depth and concurrency gate.

| Layout | Writing | Prefill | Accepted | Short checks |
|---|---|---|---|---|
| Original (dfdbbase) | 58.40 / 126.14 / 204.07 | 1602 / 1684 / 1692 | 182/398 | 19/20 |
| P16 (dfdbp16) | 51.95 / 124.58 / 194.65 | 1307 / 1384 / 1397 | 168/428 | 20/20 |
| Placement control (dfdbwide) | 54.08 / 125.61 / 199.64 | 1405 / 1603 / 1688 | 171/422 | 19/20 |

The original DBlaze layout was 11.4% faster on one writer than the
[stock original](../drafting/README.md) at 52.43 tokens/s. Acceptance
rose from 37.79% to 45.73%. Mean decode step time barely changed
(31.804 to 31.775 ms). Prefill and 4/8-client writing were within 0.2%
of stock. Stock P16 reached 54.12 on one writer, above DBlaze P16.

Relative to its placement control, P16 kept 385 additional experts
on the R9700. Median single-writer uploads there fell from 223 to
97 MiB. Mean step time fell from 34.13 to 31.75 ms. Single-writer
medians still favour the placement control. Its slowest prompt ran
at 42.88 tokens/s. Pooling 384 tokens over all three wall times
changes the order to 52.91 for P16 and 50.22 for that control.
The original wins either way (56.53 pooled). Relative to the original,
P16 lost 11.0% on one writer, 1.2% at four and 4.6% at eight. It
lost 17.4–18.4% on prefill. One start per layout cannot establish
small differences reliably.

All 36 retrievals passed. All three starts exited cleanly with power
restored and no GPU fault. The highest scoring first token agreed on
all 20 short prompts. Both controls emitted `lueb` for the correct
`lue` on `print('blueberry'[1:4])`. P16 answered correctly.
[Qwen4](../../2026-12-31-hy41-xtx/qwen4.tsv) had also passed and
failed this case in different layouts with drafting off.

[Text digest comparisons](replays.tsv) show three exact single-client
matches with the earlier DBlaze original, but none across the three
current layouts. Even the repeated original had no exact concurrent
matches. The same prompts can yield different continuations, which
also changes the acceptance workload. These results cannot establish
numerical equivalence or assign the misses to drafting alone.

Keep the original layout as the speed reference. No candidate meets
the combined quality and throughput goals for deployment.
