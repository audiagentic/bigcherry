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
For the historical prompt-executor comparison use the sources at
`c0af71203`, including its width patch.

## Wide verification and solo drafting

Build the two test architectures in separate private directories.
Use the same composed source and the rebuilt fourth-device plugin for both.

```sh
python3 -B "$lab/build.py" "$src" "$out/pair" --jobs 0 --verification pair
python3 -B "$lab/build.py" "$src" "$out/solo" --jobs 0 --verification solo
```

With two draft tokens plus the anchor, eight clients can verify up
to 24 rows. Both apply [verify24.patch](verify24.patch) after the
two architecture patches to send 9–24 rows to the queue. The queue also
takes ordinary prompts that fall in this range. It leaves 25–256
rows local and larger prompts on the previous prompt path with the
reference settings. Each producer has its own queue, with space for
384 routes per request. Four routes run in each graph launch.
Input packing crosses route boundaries.
Weighted sums never cross a token or tile boundary. A token split
between tiles can still return multiple partial sums.

The [measurements](../../../../docs/evidence/2027-01-02-eng39-splits/verification/README.md)
include a comparison with 16 routes per tile. To repeat that control,
set `tile_size` in a private copy of `fourth.h` to 16 and rebuild
both `libhyfour.so` and `fourth_check`. Keep the same model, layout,
placement, draft depth, eight draft lanes and paired draft architecture.

Test every producing rank with `fourth_check` before timing. Compare
one and eight draft lanes separately. Inspect the logged routes,
returned vectors and wait at the producer. The counters are cumulative
samples over mixed requests. They cannot measure verification alone.

The single-owner trial also applies
[solo.patch](solo.patch) to the private architecture directory before
compiling. Use the upstream header from the pin via the source root
include path. Omit the adaptive and gate patches. Keep all long KV
on logical rank zero. The single-rank DFly2.1 path on that rank uses
its own full vocabulary head. Each peer still declares a proposal
buffer for its verifier. A single writer publishes the IDs in place
through the existing bitwise attention exchange. Append
`--proposals` to the three device/plugin pairs of `check-broadcast`
to test repeated transfers with the 64-byte bound at depth two. Check each
rank's log with `check_draft_pair.verify(..., solo=True)` and verify
KV ownership before comparing the rates.

## Solo timing and burst admission

Only the lab build supports these controls. Rebuild the private
launcher after changing [locked_profile.h](../locked_profile.h).
The launcher forwards explicitly selected settings from `experts.json`.
Changing a setting only requires restarting the test server.

- Apply [idle.patch](idle.patch) at the composed engine source root
  before building the scheduler. Set `idle_batch_us` to 0–5000.
  Zero or omission keeps immediate admission. If no decoder is running
  and there is room for other requests, the scheduler can wait once
  for the remainder of that interval from the first waiting request's
  arrival. It releases the queue lock while waiting. The OS may
  wake the thread later than requested.
- The solo architecture applies [short-prompt.patch](short-prompt.patch)
  after the verification patch. Set `prompt_min_rows` in the expert
  settings to the first prompt size that uses the expert-only device.
  Values from 25 to 257 are accepted. Omission keeps 257. Steps of
  up to 24 rows always use the separate verification queue.
- Set `profile_every` to an integer from 1 to 4096 for the number of
  steps between cumulative operator tables with `profile-ops: true`.
  Subtract tables within one workload. Remove profiling for timings.
- With the single-owner cache and eight clients, test two, three or
  four proposals via `num-speculative-tokens`. Keep `draft-max-lanes`
  at one for these trials. Check each size before serving with
  `check-broadcast` and the three device/plugin pairs followed by
  `--proposals 2`, `--proposals 3` or `--proposals 4`. The payloads are
  64, 96 and 128 bytes per peer respectively.

After the standard writing and prompt trials use a fresh output folder
with `free_clients.py OUT --burst --port PORT`. This sends twelve groups
of four uncached short prompts with eight output tokens each. Compare
the earliest and latest first-token times within each group, the median
within each group and the difference in `steps_mixed` between its
snapshots. The longer writing groups have a separate latency result.

For each solo start, check the partition and donor headroom with
`python3 check_draft_pair.py LAUNCH ENGINE --placement experts.json --depth N --solo`
from the parent folder. See the [profile, settings and latency measurements](../../../../docs/evidence/2027-01-02-eng39-splits/admission/README.md).
