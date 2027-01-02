# Small-step attention projection experiments

Use the [private engine](../README.md) with the ordered Engram and paired
draft [XTX kernels](../xtx/README.md). These options are independent.
Keep the single KV pool, existing placement and two-token DBlaze
proposal for controls. Change one option at a time.

## Gate on the two peers

Set `attention.gate_rows` in the private `experts.json` to a maximum
query count from 1 through 16. Omit it or use zero for the local gate.
The setting excludes `window_heads` and `projection_heads`. It requires
three tensor ranks and the 64-head sliding gate with 256 columns per
head and a 3,072-wide input.

Each tensor rank has the same normalised layer input. The two peers
each compute 8,192 contiguous gate logits and send them to the attention
owner while it projects the query and attends to the cache. The owner
joins the two halves before the fused expansion and sigmoid. This
gather sends 32 KiB per query per sliding layer in total. It uses
the exchange plugin's existing ticket, scratch, fence and parity
protocol. No rank receives keys or values from another rank.

Larger batches use the owner's gate to keep prefill traffic unchanged.
The extra half gate on each peer costs about 720 MiB of FP8 weights
over 30 layers before scales and padding. Watch expert residency.
The local weight stays available on the owner. Long-history layers,
draft attention and the wide output projection keep their original
placement. Run `check-broadcast` first as in the parent procedure. The
probe tests each half across changing row counts. Check all three
`HY01 split gate` admission lines and all three `HY01 gate gather`
execution records on a short request. Confirm the pool sizes with
`check_draft_pair.py`.

## FP8 tile selection

Build in an empty directory with the composed source used by the lab
engine. Keep the same floating-point contraction setting as the engine.
Use a lease for the build and exclusive timing and GPU leases for the
replay. Pass the GPU selected by the operator through the visibility
mask. The sweep accepts only a single visible gfx1201 device.

```sh
bash "$lab/projection/build-sweep.sh" "$src" "$out/tile"
ROCR_VISIBLE_DEVICES="$device" "$out/tile/sweep" 0 > "$out/tile/samples.tsv"
bash "$lab/projection/plugin.sh" "$src" "$out/tile"
```

The replay rotates through more than 128 MiB of FP8 weights for each
shape. Five passes rotate the order of one, two, four, eight and sixteen
waves per block. The untuned narrow tile uses four. Every measured
variant compares a complete BF16 output against the normal path on the
same input before timing 80 asynchronous launches with HIP events.

For the serving trial copy `libhyproj.so` into the private kernel folder
and put `libhyproj` ahead of the native libraries in `server.kernels`.
The plugin selects 16 waves for three measured shapes at one to eight
rows, with the same scale and fragment layout hooks. Leave the largest
output projection (3,072 by 16,384) at four waves. Confirm the three
`HY01 projection MW16` shape messages. The isolated sweep cannot check
end-to-end reply equivalence. Check response digests against an
otherwise identical start.

## Expert routing with multiple draft lanes

For the width comparison use two proposals and eight draft lanes.
Keep the reference placement. In a private copy, apply
[verify24.patch](verify24.patch) to the assembled architecture
directory before compiling `hyv4flash.cpp`. The measured pair used
the fixed depth architecture immediately after `architecture.patch`
and `attention.patch`, before `verify/block.patch` and `projection/gate.patch`.
The width change also applies after both optional patches. Leave it
out for the control. It only changes the
row cutoff in `MoeQ::use_fourth`. It does not change the eight-client
limit or enlarge the prequeued decode buffers.

One anchor and two proposals per client give up to 24 verification
rows. The trial sends 9–24 rows through the existing fourth-device
prompt executor, which also handles ordinary prompts in this size
range. Requests through eight rows still use the prequeued executor.
Groups of 25–256 remain local and larger groups use the prompt
executor in both builds. Compare the prompt and queue counters along
with the rank stream bytes in `traffic.py` and check output digests.
