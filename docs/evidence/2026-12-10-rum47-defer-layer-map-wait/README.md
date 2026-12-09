# RUM47: the whole-helper layout starts once layer maps stop holding declare

Fix: `publish_layer_map` (moe-remote hook) only publishes the map; the wait for the helper to consume the published maps moved to
`settle_layer_maps`, called at the first mailbox instance init (`r3_moe_mailbox_device`), through the new `PendingMaps`
(`layer_map_wait.h`). Rank 1 no longer sits in 40 helper round trips between declare and its collective inits, so rank 0's
rendezvous barrier (60 s, unchanged) is reached by both ranks together. No timeout was touched.

## Card-free

`r3_layer_map_wait_test` gains a case: publishing does not wait, `settle` waits once per layer for a late-consuming fake helper
(results per layer, a second settle is empty, a republished layer adds no wait), and a never-consumed map ends at its bound
with the sticky fault and is not waited on again. The test passes.

## Hardware (one `gpu` lease, production down)

Build: main plus this change with experiment qwen4-whole-expert-device-tables (rad0101, rad0102). Layout: Qwen4 IQ8R whole-helper
(expert-split 128,128, two gfx1100 ranks, one gfx1201 head helper, p2p off, kernels libbciqr,libr3d-bc,libr3moe,libref).

| | before (same layout, main + rad0101/rad0102) | after |
|---|---|---|
| start | fails: rendezvous timed out at 1 of 2 ranks, wrong phase on both | starts, both ranks initialise |
| `layer_map_wait` total | 62.8 s, on rank 1 inside declare | 63.2 s, at the first mailbox init, after the collective inits |

Greedy token IDs, three prompts of 64 tokens, whole-helper split arm against the width-sharded helper arm on the same build:
identical on all three (64 of 64 each).

## The 1.1-2.0 s a layer the helper takes to consume

Not the hook: the helper's own bootstrap timing line (`bootstrap_stage_timing`) of the failed run gives `layer_load` 62.7 s of
which `read` 46.0 s for 31.4 GB (0.68 GB/s from a cold container file) and `h2d` 14.1 s (2.2 GB/s). The helper loads every layer's
experts before it consumes the next map; the cost is reading the container, not the handshake. A warm page cache or a faster
read would shrink it, and it no longer decides whether the engine starts.
