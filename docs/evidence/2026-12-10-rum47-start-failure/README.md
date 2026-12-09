# RUM47: why the whole-helper layout does not start (reproduced, cause found)

Reproduction (2026-12-10, `gpu` lease, production down): a main build with rad0101 and rad0102 composed
(experiment qwen4-whole-expert-device-tables), `bc-serve start` of the Qwen4 IQ8R whole-helper layout (expert-split "128,128", two
gfx1100 ranks, one gfx1201 head helper, p2p off, kernels libbciqr,libr3d-bc,libr3moe,libref). The planner's measuring engine fails
as recorded: `[r4d] all-reduce group timed out at 1 of 2 ranks`, then `kernel 'ar_oneshot_2rank_exact_host' ... called in the wrong phase`
on both ranks.

## Cause

The engine log of the failed measuring engine, in order:

1. rank 0 logs `[r4d] ar instance ... ` (its first collective init, a rendezvous) and sits in the barrier.
2. rank 1 logs nothing of its own for a long while; its declare is inside the remote-MoE layer map. At the end of the run the
   engine prints `libr3: layer_map_wait {"calls":40,"total_ns":62791035545,"max_ns":1963361005,...}`: 40 layer-map waits on rank 1,
   1.08 to 1.96 s each, **62.8 s in total**.
3. rank 0's barrier gives up after 60 s (`rv_barrier`, libr4d `bc_ar_rendezvous_impl.h`, `wait_for(60 s)`), marks the group failed;
   every later collective init on both ranks returns the "wrong phase" state error.
4. rank 1 only then reaches its first collective init (`ar instance` line, ranks 1 and 0 now both refused).

Why only one rank is late: only rank 1 publishes layer maps in the declare (the card-free fixture shows `remote_maps.size()` is 0 on
rank 0 and 40 on rank 1), each publish waits for the helper to consume it (`layer_map_wait.h`), and kernel init runs
after the whole graph is declared (`Builder::finish_instances`). So rank 0 reaches the rendezvous at once and rank 1 arrives after
40 sequential helper round trips. The shipped layouts without a helper (or without the explicit split) never publish maps at
declare time, which is why they start.

Ruled out on the way (card-free, PR #2589): the two ranks declare identical collective sequences (246 each, plain and split).
Not the 2.7.0 `init_instance` option change (same values on both ranks). No libr3 removal or rad0102 involved: the failure
needs only rad0101 plus the helper's per-layer consumption time.

## What the fix has to be

The barrier bound is a deliberate named-error guard, so no timeout change. Either the layer-map publication must not hold a rank's
declare in front of the collective inits (publish the maps after `finish_instances`, or from one pre-declare phase every rank waits
for alike), or the helper's per-layer consume (about 1.5 s a layer, 40 layers) must drop below the bound with margin. The first is
the structural fix: the rank-asymmetric work must not sit between declare and the rendezvous.

The engine log is kept in the work root; the lines quoted above are its lines 15-20 and the `layer_map_wait` line.
