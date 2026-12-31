# Hy4.1 expert weight parity on four devices

The dedicated reader for the expert-only GPU was copying row-major
signed I4 codes into a kernel that expects 16-column, 64-input
fragments. The other three devices use Radiance's normal loader.
They rearrange both the gate/up and down codes. The file byte count,
header hash, route selection and scale offsets all looked right with
the wrong layout.

The fix packs the two projections once before upload. It uses one
12 KiB tile of host scratch and leaves the BF16 scale planes alone.
There is no extra device copy or per-request conversion of weights.
**Retire results from earlier builds with an active fourth bank for
qualification**, including the earlier draft comparison. Retain the
[earlier results](../2026-12-31-hy41-locked/README.md) to interpret
the controls below. The helper control and three-rank engine used
different paths.

## How to reproduce the diagnosis

Use the [lab procedure](../../../tools/lab/hy41/README.md) on the
BC-composed Radiance 2.14.0 source, with the stock FP8 Engram RAM
conversion and trained heat order. Reserve the four cards. Use the
exclusive build lease for measurement and shared build lease for
compilation. Use separate builds and fresh work directories per arm.
Leave power at stock. The lab names the R9700 as rank 0 and the two
XTXs as ranks 1 and 2. The last logical device here is a 6900 XT.

1. Compare the entire packed buffer, including scales, against
   `moew4_frag_permute` on both projections for seven pseudo-random
   experts. The [host test](../../../tools/lab/hy41/fourth_weights_test.cpp)
   checks every byte. The prior device test already generated its
   inputs in fragment order and therefore could not detect this
   mistake. Start the scalar dot test from canonical nibble order
   instead, and use the same packing function as the loader.
2. Repeat the previous unpinned 32-per-owner experiment with
   `queue 32 9999 all+sum`. Give each owner a separate channel. For
   the comparison builds only, keep the selected routes in the
   native prompt scatter too. At prompt join, leave the native answer
   in place. Copy up to eight matching local BF16 rows per nonempty
   bucket using the scatter inverse, then compare with the corresponding
   returned rows before dispatching the next bucket for that owner.
   Check the inverse index is in range. A final packet without a next
   publication is omitted. Decode uses the normal offload path.
3. Use the explicit LEMON-7120 request in the
   [previous first-token diagnostics](../2026-12-31-hy41-locked/README.md#first-token-diagnostics).
   Compare the old reader (`dual`) and corrected reader (`matched`).
   Both had 930 comparisons across 41 layers. No sampled map index
   was invalid. Each comparison aggregates up to eight rows. The
   selected subset can vary with GPU scheduling. [Row statistics](rows.tsv)
   sum products and squared norms before taking ratios per owner.
   Relative L2 is the norm of the difference divided by the native norm.

| Owner | Samples | Cosine before | Cosine after | Relative L2 after |
|---|---:|---:|---:|---:|
| Rank 0 | 311 | 0.00294 | 0.999589 | 2.88% |
| Rank 1 | 306 | −0.00054 | 0.999577 | 2.92% |
| Rank 2 | 313 | −0.00204 | 0.999589 | 2.88% |

The discrepancy was present at layer one. INT8 activations on the
fourth GPU still differ from the local FP8 path. These are sampled
prompt rows, not a proof of equality for every route or decode step.

## Answer checks

[Serial keys](tokens.tsv) include body hashes, exact text and the
difference in log probability between MON and mon after LE where
both occur in the top five. All prompts were cold, at 8,192 tokens,
with a 16-token answer budget. For the same explicit request the
shadow comparison changed the margin from 0.033 to 15.142, despite
both answers being right. Keeping FP8 for the old prompt path alone
(`fpkeys`) still lost all four LEMON cases. With only prompt
offloading and local decode (`promptkeys`) all eight keys passed
even with the incorrect reader. The earlier `lockzero` and `lockbank`
controls left the bank idle or active, respectively.

For [concurrent requests](requests.tsv), run the 131,072-position
`pool_probe.py` groups with four and eight equal budgets, then four
unequal budgets with `--verbatim`. Use `--ranks 1` only with the
earlier external helpers. The earlier integrated control combines
the equal groups in `lockgroups` and the explicit group in `lockcopy`.
All answers must match case and digits. The separate million-position
group divides the total unevenly between eight request budgets
including six output positions each. Sampled occupancy can be lower
than the sum of budgets as requests finish.

## Live bank and negative tests

The host comparison also passed on all **4,592 real expert records**
in the locked bank (1,394 from the attention owner and 1,599 from
each other owner). All 16,758,669,312 bytes including scales matched.
To reproduce, take the model and heat order verified for the locked
build. Use `Order::load` from
[fourth_order.h](../../../tools/lab/hy41/fourth_order.h) separately
for each owner. Walk the file directory for gate entries at layers
1 through 41, slot zero, global expert IDs 0 through 511. Keep the
first 34, 39 or 39 by cold order within each owner. Read one full
expert from the gate offset. Apply the two transformations in
[fourth_weights_test.cpp](../../../tools/lab/hy41/fourth_weights_test.cpp)
to independent copies of each record and require exact equality.
Reject repeated layer and expert pairs and require the counts above.

The unpinned `tiled` diagnostic used the corrected reader and the
same bank and policy as `lockbank`. During four concurrent equal
requests the first returned LEMON-7120 correctly. Three lost their
connection. The device fault report named the grouped XTX prompt
kernel on rank 2. A page was absent and the engine exited. The next
two groups could not connect. No throughput figure is reported for
this failed trial. The fault report identifies the running kernel
but does not establish whether a weight pointer, index, transfer or
another operation was responsible.

With no visible KFD processes, one XTX retained 25,454,190,592 bytes
and the driver refused further access. The `keyonly` retry stopped
in measurement with no visible HIP devices. No model request ran.
The earlier diagnostic `rows` using device-side logging also stopped
before giving a comparison. Both failures are excluded from the
numerical tables. Keep unpinned grouped prompts disabled. The private
launcher now requires fixed placement for that kernel. The dedicated
native target already fixes placement at admission.

[Memory samples](memory.tsv) come from the isolated runs above. Host
availability and swap were sampled every second. Device usage was
sampled every two seconds after readiness. Peaks can miss short
allocations. The `tiled` row includes the failure. For large local
traces, the inventory digest hashes sorted lines of file SHA256,
two spaces, relative filename and newline under each run directory.
The [manifest](manifest.json) names the build and traces. Check the
compact evidence with `sha256sum -c SHA256SUMS` here.

## Locked target status

The dedicated target rebuilt from the pinned source and SDK using
`rebuild.sh --locked`. The build-time comparison passed, all 129
runtime file hashes verified and the 43 lab tests passed. The
launcher restriction for separate experiments was added after that
build. It affects only the wrapper path after the native build exits.
The 43 tests passed again including rejection of unpinned grouped
policies. The HIP scalar test compiled. Its execution, service recovery,
the full 16-request comparison, the shared million-position groups,
cold and warm latency, throughput at 1, 4 and 8 clients, and the draft
ranking remain open on the corrected locked build. No deployment.
