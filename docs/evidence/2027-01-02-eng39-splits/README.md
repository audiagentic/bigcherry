# Hy4.1 attention placement with integrated experts

Private [ENG39](../../planning/active/tuning-radiance-engine/ENG39.md)
measurements. The model can use one long-history cache across three
tensor ranks. Moving long-history layers to the XTX pair saved memory
on the R9700 but slowed generation at every tested concurrency. No
production layout or release changed.

## Method

The [lab build and probes](../../../tools/lab/hy41/README.md) used
Radiance 2.14.0. The R9700 was rank A. Two RX 7900 XTXs were B and C.
A fourth device, the RX 6900 XT, ran whole experts from all three
ranks inside the engine, with prequeue, tile width four and weighted
partial sums. No helper process ran. Engram stayed in RAM. Every arm
requested 1,048,576 shared INT8 positions, eight slots, a 1,024-row
batch limit, exact transport and a 4 GiB host overlap tier. The
publication run received only 3,688 MiB of that tier. The engine
checked 3,280 hot pins on A and the pinned complement of the cold
banks on B and C. XTX clock limits were 2,750 MHz with zero voltage
offset. The harness checked readback and restoration on exit.

After the [standalone HIP launch failure](../2027-01-02-eng39-attention/README.md),
the owner authorised resuming with the engine's AQL backend. The
corrected harness passed 30 broadcast cases on each rank. The extended
version passed 44 per rank including compact 8- and 16-head transfers
up to 1,024 rows. The grouped prompt and modified FP16 kernels from
the [earlier fault window](../2027-01-01-hy41-fault-window/README.md)
were excluded.

Each measured arm started a new server under exclusive build and GPU
leases. Eight serial retrievals and a concurrent group of four had to
match exactly with no cached prompt tokens. See the actual per-request
lengths in [scores.tsv](scores.tsv). Screening used 2,048 and 8,186
tokens. The original control and publication used 8,192 and 32,762.
The subsequent timing prompts and generation budgets were identical.
These are partial-load checks of a full-size allocation. They do not
prove recall, pressure behaviour or checkpoint recovery at 1M.

Run `quality.py` for the 20 short deterministic checks, then
`free_clients.sample` three times at 1, 4 and 8 clients for writing
and again for prefill. Use trial numbers 10–12 for single-client
writing and 0–2 elsewhere. Reject cached input or incomplete output.
Writing is total generated tokens (128 per client) divided by group
wall time, including the prompt. Prefill is total input tokens divided
by group wall time through the first output token. Report the median
of three groups per cell. Repeated groups within one start do not
measure variation between starts.

## Reading the records

* [scores.tsv](scores.tsv) contains measured medians and the runtime
  overrides to reproduce each arm. Set `experts_per_rank` to the
  widths and `cold_experts_per_layer` to the cold counts. In
  `attention`, use the broadcast flag, `window_heads`, `projection_heads`
  and `layer_pairs` columns. Counts follow A/B/C order. KV MiB are
  rounded from byte receipts. Zero indicates less than half a MiB.
  Resident counts are from admission. Host availability is the minimum
  sampled on this host and includes other processes.
* [rates.tsv](rates.tsv) gives every group and rank-counter deltas.
  `free` means writing and `batch` means prefill. `median_client_tps`
  uses server timings for individual requests. Stream bytes estimate
  nonresident demand. Host-to-device bytes are engine counters. The
  reduction counter excludes the new broadcast and stripe operations.
  None of these counters measures total PCIe bus traffic.
* [answers.tsv](answers.tsv) gives each check's outcome and first-token
  score. Four arms (r184, r208, cold and p16c) answered the Python slice with
  `lueb` instead of `lue`. Their first token was correct. This also
  happened in [earlier trials](../2027-01-02-hy41-drafting/README.md).
  Exclude all four from candidate selection.
* [manifest.json](manifest.json) identifies the build, private run
  records and binary digests. The initial P16 screen may overlap
  short CPU compilations. Use p16repeat for the isolated result.

## Long history and sliding windows

L1, L2 and L3 put one, two or three long layers on each peer. B takes
the first entries of [1, 9, 17] and C takes the first entries of
[5, 13, 21], in zero-based order. The five draft taps stay on A.
The ranks still process successive layers in dependency order. Each
long layer executes on its owner. The sliding head splits run local
heads in parallel. The expert and tensor roles are independent of
which card owns the layer.

| Arm | Long layers A/B/C | KV MiB A/B/C | Writing at 1 / 4 / 8 | Matched control |
|---|---|---|---|---|
| control | 12/0/0 | 8818/0/0 | 40.99 / 127.98 / 205.32 | original |
| l1 | 10/1/1 | 7378/720/720 | 38.25 / 123.22 / 198.69 | r184 |
| l2b | 8/2/2 | 5938/1440/1440 | 35.32 / 118.87 / 189.71 | r192b |
| l3 | 6/3/3 | 4498/2160/2160 | 32.47 / 112.44 / 171.34 | r208 |

L2 first refused admission when one peer could pin only 4,947 of
4,961 required experts. Moving the cold bank from 34/39/39 to
30/41/41 kept the same fourth-card total and admitted both l2b and
its matched control. L3 freed 4,320 MiB on A but widened its expert
partition to 208. The 208-wide control was already slow. At eight
clients, prefill fell from 1,691 on the original control to 1,400 with
208 experts on A and to 1,272 after moving six layers.

S8 and S16 split all sliding operations 48/8/8 and 32/16/16. The
first S8 attempt refused capacity because the planner continued to
charge a window-only peer after its windows reached their cap. After
the fix, each peer used about 177 MiB for its local windows with a
common long-history block table. A host-backed allocator fixture
checked the inverse, a pool one MiB short, and shared block counts.
The initial window and history trials also exposed an excessive host
reservation when peers had KV. They are useful for memory and timing
diagnosis only.

## Generation and prefill

All 21 completed arms had drafting off. The 252 retrievals passed.
Of 420 short-answer checks, 416 passed. The arms below scored 20/20.
Rates are aggregate tokens per second, in client order 1 / 4 / 8.

| Arm | Writing | Prefill |
|---|---|---|
| control | 40.99 / 127.98 / 205.32 | 1640 / 1684 / 1691 |
| publish | 40.78 / 127.72 / 206.34 | 1614 / 1641 / 1642 |
| r176 | 40.41 / 128.69 / 206.99 | 1612 / 1694 / 1704 |
| p8n | 40.92 / 129.50 / 202.78 | 1514 / 1558 / 1567 |
| p16repeat | 43.03 / 127.75 / 197.06 | 1347 / 1397 / 1402 |
| s8cap | 42.04 / 129.14 / 197.48 | 1581 / 1621 / 1626 |
| l1cap | 38.22 / 123.40 / 197.30 | 1481 / 1592 / 1610 |

Publishing each attention result directly halved the recorded
all-reduces from 10,752 to 5,376 on the first single-client writing
group. Writing stayed within 1% of control. The host KV tier differed
so this comparison alone cannot isolate the effect of publication.

P8 and P16 split only the gate and output projections of sliding
attention. They leave all KV on A. The isolated P16 repeat used
184/164/164 expert widths. It gained 5.0% over the original control
on one writing stream but lost 17.9% of single-client prefill and
4.0% of eight-client writing. The widths differ from the original
control. At fixed 176/168/168 widths, P8 (p8n) also traded prefill
for a small single-stream gain over r176. Keeping the original
attention ownership with 176/168/168 was competitive at eight clients.
The small differences between single starts do not establish a winner.

## Host reserve correction

The donor cap used to apply only when A owned all KV. Apply it to
each rank after allowing for required expert spill, independent of
attention ownership. With 1,536 MiB per rank, optional reserve fell
from 34,370 MiB (s8b) and 35,370 MiB (l1) to 4,608 MiB. Pinned host
memory fell from 126.99 to 97.92 GiB for S8 and from 124.29 to
94.25 GiB for L1. The matched pairs retained identical KV allocations,
expert counts and 4 GiB of host overlap. The admissions fixture and
38 lab tests with 12 subtests passed. The log checker rejects absent
or excessive aggregate spare receipts when a cap is requested.

## Stop and next check

The last complete run ended at 01:44:08 UTC on 2 January. Two R9700
faults occurred in a separate ENG29 harness in the AQL copy kernel.
Stop excluded the next draft control before readiness. The server
exited with status zero and both XTX clock limits returned to their
previous values. No Hy4.1 arm reported a GPU fault in this series.
The other harness reportedly passed on switching its map to the
engine's pinned allocator, which the Hy4.1 exchange check already
uses. This does not establish a cause for earlier Hy4.1 faults.

Keep the split modes experimental. Neither the 100 token/s writing
target nor the 2,000 token/s prefill target was reached. After
clearance, repeat the exchange canary before comparing draft-on
control and split runs. Full occupancy and restore checks remain open.
