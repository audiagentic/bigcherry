# Hy4.1 four-device prefill after the two GPU faults

The [two previous failures](../2027-01-01-hy41-recovery/README.md)
left the original grouped prompt kernel quarantined. The new control
uses the registered W4A8 fallback for prompts over eight tokens.
No serving layout or installed runtime changed.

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

Reproduction commands are in the [lab guide](../../../tools/lab/hy41/README.md#grouped-expert-prefill-on-the-xtx-pair).
The manifest records the input digests. Raw pointer logs stay local.
