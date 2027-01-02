# Hy4.1 wide expert verification and a single-device drafter

2 January 2027 UTC. [ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
and [HY01](../../../planning/active/run-hy41/HY01.md).

## Results

Median aggregate tokens/s at 1 / 4 / 8 clients, three trials per cell.
An eight-lane cap permits drafting throughout these loads. A one-lane
cap stops drafting while more than one sequence is active. The small
proposal counts at four and eight clients come from transitions into
or out of concurrent work.

| Trial | Arm | Writing | Uncached prefill |
| --- | --- | ---: | ---: |
| Reference, split draft, cap 1 | `dfdbsweep2` | 59.69 / 128.62 / 205.84 | 1609.76 / 1679.26 / 1689.65 |
| Previous prompt path for 9–24 rows, cap 8 | `dfdbrfwide` | 59.73 / 93.50 / 181.92 | 1582.83 / 1684.71 / 1691.49 |
| Queue, 16 routes, cap 8 | `dfdbvq16` | 54.27 / 93.12 / 176.87 | 1591.81 / 1677.64 / 1688.83 |
| Queue, four routes, cap 8 | `dfdbvq4` | 59.65 / 92.67 / 176.10 | 1606.04 / 1681.63 / 1695.30 |
| Split draft with fewer pins, cap 8 | `dfdbvq4p` | 58.65 / 93.74 / 177.54 | 1537.88 / 1657.46 / 1687.13 |
| Solo draft, cap 8 | `dfdbvs4` | 60.08 / 95.30 / 188.88 | 1493.28 / 1648.27 / 1689.49 |
| Solo draft, cap 1 | `dfdbvs1` | 60.12 / 128.53 / 204.92 | 1482.84 / 1674.80 / 1694.46 |
| Solo draft, cap 1, rebalanced experts | `dfdbvs1move` | 62.44 / 128.29 / 205.58 | 1614.49 / 1674.14 / 1678.76 |

**Best single writer.** Run the whole DBlaze drafter on the R9700
and allow two proposals only while a single sequence is active.
Distribute the 512 experts per layer as 160/176/176 across the R9700
and two XTXs. Send 24/44/44 cold experts per layer respectively to
the 6900 XT. Each XTX pins 5,412 local experts, up from 5,166.
The 6900 XT still holds 4,592 copies across 41 layers.

Writing improved 4.6% at one client versus the reference. The three
trials were 54.90, 62.44 and 62.60 tokens/s versus 54.03, 59.69 and
60.23. Mean decode step time fell from 30.99 to 29.77 ms despite
acceptance slipping from 45.73% to 45.02%. The expert stream counters
summed across ranks fell from 13.02 to 9.49 MiB per output token
(14.63 before rebalancing the solo layout). Each counter covers
the whole writing request, including its prompt.

The reference retained a small lead at four and eight clients
(under 0.3%). All three prefill medians stayed within 0.7%.
First-token latency on the four-client writing request increased
from 229 to 304 ms. The trials ranged from 208 to 321 ms on the
reference and 299 to 307 ms on the new layout. Check this on longer
workloads before choosing a default.

**Quality and limits.** All eight starts passed retrieval. The final
layout answered 20 of 20 short questions correctly. Each other start
scored 19, returning `lueb` for the Python slice whose answer was `lue`.
Only one of 39 free-writing replies on the final layout matched the
reference byte for byte. Different generated tokens affect routing
and timing. Three trials per cell and one start per configuration
do not establish equivalent quality or a repeatable speedup.
The tests allocate the full cache without filling it.

## What changed

**6900 XT verification.** All three producers could prequeue and
pre-sum up to 24 rows. This worked, but moving 9–24 rows from the
prompt executor to the prequeue did not beat the previous result
with eight draft lanes. Larger tiles slightly improved concurrent
rates over four-route tiles, by less than 1%. They changed all three
single-writer outputs against the reference. Acceptance fell from
182 of 398 proposals to 172 of 418. The mean step cost barely changed
(30.99 vs 30.88 ms). Keep the four-route reduction boundaries.

**Drafter.** The R9700 needs space for the full draft head and MLP.
We reduced the owner pin count from 80 to 76 per layer for both the
solo runs and their matched split-draft control. The pin limit is
a floor on residency. The actual counts changed from 3320/5202/5202
on the matched split to 3118/5443/5443 on solo. All three ranks
still verify. Across 41 expert layers the 6900 XT holds 20/46/46
cold copies per layer for the respective ranks, except in the final
placement test.

At eight clients with eight draft lanes the solo run improved
writing by 6.4% over that matched split. It took 234 decode steps
averaging 63.98 ms. The reference took 381 averaging 35.79 ms.
At the observed step counts solo had to average about 58.3 ms for
equal decode time. Four clients needed about 48.5 ms and took 67.14.
These comparisons exclude prompt processing. Gating the solo draft
to one lane recovered concurrent throughput, but reduced single-client
prefill by 7.9% against the reference.

In the final run pre-summing avoided 15.0% of return vectors for
the owner and 21.6% for each XTX. These rates include all queue
samples. Wide verification alone did not recover the cost of
drafting on concurrent requests.

## Checks

Both tile sizes passed 1,000 changing batches per producer. The
proposal broadcast passed 512 cases per rank. Both private
architecture variants compiled. The native admission fixture passed
with its matching default policy, as did 42 Python tests and 12
subtests. Across six new starts and two historical controls the
checks covered 144 timed requests or groups and 160 short answers.
All new starts restored power settings and exited cleanly. No GPU
fault occurred in these trials.

## Method

Hy4.1 with DBlaze V3, two proposals, eight available clients,
1,048,576 INT8 KV slots on the R9700, 4 GiB of host KV in overlap
mode and Engram in RAM. The XTX clock cap was 2750 MHz with zero
voltage offset. No production layout changed. These are lab
measurements, not release qualification.

The reference and previous wide run are [prior measurements](../projections/README.md).
Each new start had to identify the converted model, report the expected
draft split, placement and KV pools, retrieve eight serial keys at 2,048 tokens each and
four concurrent keys at 8,186 prompt tokens each, then stop cleanly
and restore the clock settings. No grouped XTX prompt kernel or
experimental FP16 accumulator was used.

The 6900 XT takes cold routes from three producers. Each producer
publishes a single request to a prequeued graph. The new queue holds
up to 24 token rows (384 routes). A route tile limits the number
of experts processed together. Multiple routes of the same token in
one tile return a single weighted vector rounded to BF16. Changing
the tile width can change rounding and generated text.

The solo drafter borrows the R9700's sparse KV and sends just 16
32-bit proposal IDs at the configured maximum batch. Both peers
retain a local proposal buffer. The target remains split across
three cards. The [lab instructions](../../../../tools/lab/hy41/projection/README.md)
describe both builds and the exchange test.

## Reading the data

- [Scores](scores.tsv) report actual resident experts and correct
  short answers. [Answers](answers.tsv) give each short case.
- [Rates](rates.tsv) contain all three trials per concurrency and phase.
  Writing counts 128 output tokens per client over wall time, including
  the prompt. Uncached prefill counts 1,478 input tokens per client
  through the first output. These are different requests.
- [Groups](groups.tsv) separate end-to-end throughput, per-client
  decode, pooled draft acceptance, step cost and output digest matches
  against the reference. See [individual replies](writing.tsv),
  [acceptance by position](positions.tsv) and [workloads](workloads.tsv).
- [Queues](queues.tsv) use the last cumulative sample from each
  producer across the whole run. The fraction of vectors avoided is
  one minus returns divided by routed experts. These samples include
  different mixes of requests and exclude prompt-executor work. The
  producer's wait is only time exposed at the join. Overlapping
  times from different cards cannot be added to get step latency.
- [Manifest](manifest.json) identifies private raw artifacts and
  digests. Source changes and command details live in the lab tree.
