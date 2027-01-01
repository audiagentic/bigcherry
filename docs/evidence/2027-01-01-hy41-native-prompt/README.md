# Hy4.1 four-device prefill and three GPU faults

The [two previous failures](../2027-01-01-hy41-recovery/README.md)
left the original grouped prompt kernel quarantined. The new control
uses the registered W4A8 fallback for prompts over eight tokens.
No serving layout or installed runtime changed.

**Qualification stopped.** A third GPU fault occurred with the
normalized FP16 trial below. Keep all new paths experimental and
suspend card runs pending investigation.

## Control

The R9700 owns attention and one shared 1,048,576-position INT8 cache.
The XTX pair participates in tensor parallel work and holds fixed
expert sets. The RX 6900 XT is an expert-only device. The Engram
tables are in pinned host RAM. Drafting is off.

[Two fresh starts](service.tsv) used separate quiet leases. Prompt and
generation rates below are aggregate tokens per second, each the median
of three rounds at that client count. Generation uses 128 output tokens
per client. The separate long prompt test counts 24,226 uncached tokens
across three prompts and divides by their total prompt time.

| Start | Prompt, 1 / 4 / 8 | Generation, 1 / 4 / 8 | Long prompt |
| --- | --- | --- | --- |
| First | 703 / 751 / 761 | 38.47 / 114.99 / 187.77 | 739 |
| Second | 705 / 754 / 763 | 38.63 / 115.39 / 188.36 | 748 |

Before timing the first start, all eight 8,192-token single requests
returned their exact keys with no cache hits. All 16 concurrent answers
also matched across four equal, eight equal and four unequal lengths,
each group reserving 131,072 positions including the output budgets.
The tool request passed. Both starts scored 20 of 20 quality cases and
matched 35 of 40 short prefixes from the comparison service. Neither
start recorded a host swap-out or an out-of-memory kill. These loads
alone do not qualify a full cache.

## Pointer monitoring

Both monitored starts used the same fallback GPU plugin. The host
sampled all four 86-entry weight tables immediately before and after
large projections on their issuing streams. After draining a step,
it compared both snapshots with the host bindings and replayed the
withdrawn kernel's wave selection using the captured offsets and
sorted routes. It checked the partial tiles and the masked tail
for gaps, duplicates and out-of-range activation rows. The final
offset counts live routes on one owner. It may be smaller than
the number of slots. Both projections use the same routing, so
the totals count each layer's routes twice.

The [initial trace](trace5.tsv) passed the serial and equal four-client
cases. All 10,888,288 pointer comparisons across 31,652 dispatches
matched. The ordinary allocation map identified the table buffers
but could not establish the data spans. The next trace also consulted
the paging and elastic reservation maps. In the tables, `unknown`
counts unverified tensor spans and `outside` counts unverified
weight spans for active experts.

The [expanded trace](trace7.tsv) passed all eight single requests
and all four simultaneous 32,762-token prompts. Across 31,652
dispatches it found zero unknown spans and zero pointer differences.
The replay covered 515,844,288 slots, of which 169,281,534 were live.
There were no unaccounted rows.

All three [fault packet signatures](fault-shapes.tsv) match the
3,072-column gate/up projection on the second XTX. In both traces
only that width had the recorded offsets of the input, scale, sorted
routes and route boundaries relative to the output. As a cross-check,
using the page containing the first observed table as the allocation
base, the old reports' table offsets map to distinct gate/up tables,
zero-based slots 32, 14 and 38. These are table positions, not expert
IDs. They identify the projection without identifying the particular
load or store that faulted.

These are step-boundary observations on a fallback with additional
copies and replay disabled on the two observed ranks. They cannot
exclude an in-flight transient, register error or instruction-specific
fault. No faulting instruction or hardware cause has been established.

## Standalone comparison

The [projection results](projections.tsv) use deterministic data, 172
expert slots, two projection widths, seven batch sizes and two route
distributions. Each configuration compares 291,520,512 BF16 words
per card against the registered fallback across 28 cases. Output
buffers start with different canaries. Repeats must be stable and
finite. Any word difference excludes a candidate from service tests.
The card column identifies the first and second XTX. The microseconds
measure repeated launches with fixed buffers. They exclude request processing.

The guarded wave replay retained the old grouping and math, with
a redundant dispatch record and pointer checks. Each card correctly
flagged deliberately inconsistent launch arguments, expert bindings,
offsets and sorted indices in the applicable partial-route cases.
Neither card faulted. Each differed from the fallback in 15,857
output words. The withdrawn service kernel stayed disabled.

### Rounding isolation on the guarded wave

Each change below builds on the preceding row. All trials used the
same input seed, guards, routing and output conversion. Counts are
different BF16 output words out of 291,520,512 on **each** XTX.
Both cards gave the same counts.

| Standalone build | Change | Differences |
| --- | --- | --- |
| First replay | Default compiler contraction | 15,857 |
| 0 | Disable contraction as in the service plugin | 11,421 |
| 1 | Start each 16-product matrix instruction at zero and add its result to the running FP32 sum | 4,400 |
| 2 | Give both operands the reference order of four-element groups, 0, 2, 1, 3 | 9 |
| 3 | Restore the activation exponent before FP16 matrix multiplication | 0 |
| 4 | Change the normalized operands to BF16 | 0 |

The [instruction counts](math-isa.tsv) include the guarded kernel
and its product function. The first standalone build fused multiply-adds
in the scale fold. The plugin builds already use `-ffp-contract=off`.
The first count therefore describes the standalone comparison only.
The counts are static. In build 4 the compiler emitted a separate
function containing the matrix instruction.

Placing E4M3 fields directly into FP16 bits leaves the activation
divided by 256. For example, the smallest positive E4M3 value,
2^-9, becomes 2^-17, a subnormal FP16 input. Moving that factor of
256 from the final scale to the input preserves the real-number
expression but changes the range seen by the matrix instruction.
This isolated the last nine differences. It does not establish a
particular hardware rounding mechanism or explain a GPU address
fault. The result establishes agreement for this input set.

### Registered projection trials

The native candidates kept the existing grouped memory path and
changed the fragment arithmetic. With a running matrix accumulator,
11,405 words differed using FP16 and 11,406 using BF16 on each card.
Adding the previous sum separately after each group of 16 products
cut the FP16 count to 4,394. The final comparison also interleaves
four-byte groups in the same order as the compatibility shim.

With the separate add and the same word order, FP16 differed in nine
places on each card. BF16 matched all 291,520,512 words on each card.
For the 1,024-token, 5,461-live-route case, adding the gate/up and
down projection means gives 10.23 and 10.58 ms on the two XTXs,
compared with 21.21 and 20.85 ms for the control in the same trial.
These are isolated projection times. The engine still has other
work and waits between devices.

### Selecting the next engine trial

All four rows below matched the complete BF16 reference on each XTX.
The times add the gate/up and down projection means for the same
1,024-token, 5,461-route input. They exclude communication and the
rest of the model.

| Registered implementation | First XTX, ms | Second XTX, ms |
| --- | --- | --- |
| BF16, scalar widening | 10.23 | 10.58 |
| BF16, packed widening | 5.83 | 5.91 |
| BF16, packed activations and a smaller weight lookup | 4.37 | 4.41 |
| FP16, exponent restored before multiplication | 3.74 | 3.89 |

The smaller lookup uses the signed grid's 16 weight levels. The
activation path still accepts all finite E4M3 codes. A host check
compared all 65,536 combinations of four signed codes against the
general conversion. The normalized FP16 version instead restores the
factor of 256 on **both** E4M3 inputs before multiplication and omits
the corresponding factor of 65,536 after accumulation. The existing
group scales remain in place. It was the faster exact registered
implementation on both devices and went on to the service test.
The smaller weight lookup has no service measurement.

Reproduction commands are in the [lab guide](../../../tools/lab/hy41/README.md#grouped-expert-prefill-on-the-xtx-pair).
The manifest records the input digests. Raw pointer logs stay local.

## Native engine trials

The engine kept the registered route and weight path. Only the XTX
plugin differed among the 129 runtime files. The first version matched
the reference BF16 order. The second widened four E4M3 bytes at a time,
with a table for the eight subnormal magnitudes. Both passed the 28
standalone cases on each XTX before their respective engine starts.

The [retrieval trial](retrieval.tsv) used eight uncached 8,192-token
prompts in series. Prompt hashes and keys matched the withdrawn run.
Each start continued with three groups with 131,072 positions
including outputs. The group time is the last reply in seconds.
All completed retrieval starts returned 24 exact answers and passed the tool check.
The two rate columns use the [control protocol](service.tsv) above.

| Trial | Serial tok/s | Seconds, 4 / 8 / unequal 4 | Prompt tok/s, 1 / 4 / 8 | Generation tok/s, 1 / 4 / 8 |
| --- | --- | --- | --- | --- |
| Control | 756.25 | 176.84 / 174.05 / 177.78 | 703.23 / 751.45 / 760.91 | 38.47 / 114.99 / 187.77 |
| BF16 | 1242.10 | 107.63 / 107.28 / 108.22 | 1226.59 / 1269.86 / 1279.39 | 41.01 / 127.47 / 204.8 |
| Packed BF16 | 1610.67 | 82.21 / 82.15 / 82.44 | 1694.27 / 1710.55 / 1719.56 | 41.45 / 130.19 / 209.5 |

The withdrawn kernel reached 1,919.88 tok/s on the serial test and
faulted during the next group. It has no valid four-client timing
from that start. No deployment or release qualification follows from
these short trials.

## Third fault on the registered path

The normalized FP16 trial (norm14) matched all eight key answers
at 1,847.61 prompt tok/s with the same hashes and zero cached tokens.
It then faulted during the four simultaneous 32,762-token prompts
on logical device 2. The queue report names the registered
`moe_gemm_q_kernel` on the second XTX. The plugin used the upstream
launcher and weight access with **modified** arithmetic. Its digest
differs from the fallback. The other 128 runtime files matched.
The withdrawn `xtx_prompt` was absent. No concurrent result, rate
series or full-cache qualification is claimed for this build.

All three reports point to the same gate/up shape and device with
different weight tables. The third fault does not require the original
kernel. Both FP16 trials faulted in service despite different code
paths. The BF16 trials completed this workload, but that observation
cannot distinguish a timing effect, a shared input problem or a
device fault. The standalone arithmetic corrections have no proven
link to the memory error. The two traces used the fallback, so they
do not show the failing launch itself. Remaining GPU runs were
cancelled. No production changes or card resets were made.

The private native patch retained here is the completed packed BF16
trial. The normalized FP16 variant is excluded.
