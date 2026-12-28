# rad0033_ts3_once

## Summary

In the exact two-shot's second hop a rank stores every reduced word of its shard once per peer, into its slot in that
peer's scratch. Over peer access those are different cards' memories. Through the host mailbox every rank's scratch is
pinned host memory that every card maps, so the copies are the same bytes written twice across the writer's own
link: at three ranks a rank that owns half of the message sends all of it in the second hop where half would do.

Under the axis `ts_once` (0, 1; default 0) of the all-reduce rows, on a host-mailbox instance:

- a rank writes its reduced shard once, into region B of its own slot in its own scratch. The wide family never uses
  that slot otherwise: a rank's own contribution comes from its input;
- each peer assembles that shard from the owner's scratch instead of its own, in the plain assemble and in rad0032's
  fused step.

The handshake is unchanged: the owner publishes the step's flag after its stores have drained, and peers read only
after seeing it. The slot's parity alternates per launch as before, and a rank reaches launch k + 2, the next writer
of the same parity, only after every rank has finished launch k. The reduced words are the same, so the bits are too.

Selected per run with `--tune-pin` (rad0022), e.g. `all_reduce:nblocks=4,nthreads=256,ts_once=1`. Over peer access
the axis is ignored.

## Outcome

Validated in the serving recipe. VTP36, XTX + XTX + R9700 without peer access; numbers and the ABBA of the combined setting
are in rad0032's README and VTP36.md. Alone it takes the XTX ranks' 32-row decode call from 81 to 72 us; with the
duplex weights (rad0032) to 65 us. In a pipelined prefill it is worth about 10% of a 1024-row call beside four fused
pieces with the settled weights, and nothing measurable once the duplex weights are on.

## Detail

- `r4d_ar_twoshot_Nrank_exact.hip`: the kernel takes `ts_self` (this rank's own scratch, null for upstream's copy per
  peer); `reduce2_once`, the fold with one store, as a loop of its own so that the upstream fold's loop is untouched;
  the two readers of a peer's region B take the owner's scratch when `ts_self` is set.
- A first form derived the pointer from the kernel's `restrict` scratch pointer and chose the store inside the fold's
  loop. That made the upstream fold 13 times slower on gfx1100 with the option off, which is why the once form has its
  own argument and its own loop.
- `r4d_ar_entry.hip`, `r4d_rows.cpp`, `r4d_args.h`, `r4d.h`: the axis on every all-reduce tunable table, its reader,
  and the three-rank launch's `once` argument (host mailbox only).
- Source-pinned to radiance v1.17.0 (19d4e8fe); after rad0032.

### Promotion record

Model: Qwen3.8-27B MXFP4 and w8a8 (.rad), TP3 over two RX 7900 XTX and an R9700
Mechanics: the patch's tests in tools/tests/patch pass and patch-lint is clean on the promotion PR; the lane builds carrying it (VTP logs named below) build and serve.
Activation: rad0031 (diagnostic, on only with its timeline env) emitted the push, peer-wait, reduce and assemble stamps that VTP36.md used to split the three-rank two-shot, and its stamps are the activation proof for rad0032/rad0033; rad0021 weights 4,4,1 and rad0032 duplex weights are reported in the all-reduce setup; rad0024 hands decode-sized messages to the host-mailbox one-shot above ts_min=32768 elements; rad0033 ts_once writes the reduced shard once (XTX 32-row decode call 81 to 65 us); rad0022 pins all_reduce:nblocks=4,nthreads=256 through the tune pin the engine echoes at start (VTP14.md, VTP31.md experiments 1 and 3, VTP36.md).
Identity: rad0031 is read-only timing (unset, the kernel takes no stamp and does the same work); output byte-identical in every arm: rad0021 byte-identical, rad0024 greedy hashes identical, rad0022 greedy identical, rad0032 bit-identical (VTP14.md, VTP31.md, VTP36.md).
A/B: 2x ABBA on one binary. rad0021 4096-token TTFT -11% at one stream, decode unchanged; rad0024 4/6/8 streams +5.0/+3.5/+6.1% vs ts_min=0, one stream and TTFT unchanged; rad0022 +1.7/+6.7/+3.5/+5.7% at 1/4/6/8 streams; rad0032 with rad0033 2048-token TTFT -24% (w8a8) and -27% (MXFP4), 8 streams +14% and +17%.

## GLM15 6c experimental prompt exchange

The default `ts_coded_min=0` keeps the original slot size and launch. A positive
value is the minimum number of BF16 elements per exchange. The candidate uses
four 1,024-thread blocks and four pieces for the three-rank host split with
weights 64/64/0. It reuses the exact codec and its raw fallback per group of
64 values. Both nonempty shards must contain whole waves. Other geometries
and launches under a block limit below four use the plain path.

The option increases pinned memory at initialization. At 2,048 × 6,656 the
18 payload slots together grow from 468 to 822.66 MiB. The original window
and duplex eligibility use the plain capacity. Ranks check the selected slot
size, limits and duplex table at rendezvous. A mismatch refuses startup.
No layout enables it.

The architecture already sets `overlap=1` for the second lane's reductions.
These always use the plain exchange. A serial reduction of the same size
can still use coding. At width 6,656 a threshold of 524,288 elements admits
79 rows. The isolated bench began at 128 rows, so rows 79–127 have no
separate timing result.

Overlapping and serial declarations can share an instance. When coding is
enabled the peers check the overlap flag at each declaration, including cache
hits. Both barriers are at startup. The launch reads the frozen geometry.
With coding disabled there is no additional synchronization.

### Three-card Glimmer check

On captured residuals the four-piece exchange produced identical bytes to
plain exchange at 128–1,024 rows. Coding overlapping reductions too slowed
a cold 32K prompt by 13%. The retest kept those reductions plain.

The retest used the three-card 16/8 test layout with only the threshold
changed between starts (0, 524288, 524288, 0). The two host libraries
were privately relinked with the overlap rule. All device functions
matched the earlier build. At eight clients throughput rose from 541 to
561–563 tokens/s (+3.6% and +4.2% in the two orders). Mean time to first
token fell from 0.61 to 0.52 s. Decode-only steps stayed near 23.38 ms
at one client and 59.72 ms at eight. The three cold 32K prompts per start
took 13.61–13.67 s plain and 13.33–13.70 s with the option enabled.
Each start passed eight long and eight short checks. All four answer
files matched byte for byte.
