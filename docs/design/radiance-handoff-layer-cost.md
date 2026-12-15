# Layer-aware helper placement (the fixed cost of a handed-off layer)

Status: design, not built. Nothing here has been measured yet; the numbers below are reading of the source or a subtraction.

## Problem

A layer in which the helper owns at least one expert is handed off: on every decode step it runs the publish op, the
re-scatter, the inject-prepare op and the inject op, whether or not any route of that step belongs to the helper
(`arch/common/bc_moe_remote_block.h`, `moe_mailbox_ops.hip`). A layer in which the helper owns nothing is not handed off
(`layer_needed`, frozen at graph build) and pays nothing.

The owned set is chosen by heat alone (`experts.cpp`, hot-first). It therefore touches nearly every layer, each with a few
experts. On a Qwen4 decode run about 3% of layer steps called the helper, while every one of the 40 layers paid the fixed
hand-off cost. The placement has no term for that cost.

## Objective

For layer `l`, with `R_l` the expected helper-served routes per step from the owned experts in `l` (heat share times
routes per step) and `g` the engine time one such route would otherwise cost, keep `l` handed off only if
`R_l * g > F`, where `F` is the fixed engine time per handed-off layer per step. A layer that fails is given no helper
expert; its share of the helper's capacity is re-spent on the next-best experts of the layers that remain. Capacity (the
helper budget) is unchanged.

`F` and `g` are inputs, never constants in the code. With no measured `F` the placement is exactly today's (no layer is
dropped), so the change cannot move any existing plan.

## Measured inputs

| input | meaning | how it is measured |
|---|---|---|
| `handoff_layer_fixed_ns` (F) | engine time one handed-off layer adds to a step in which the helper gets no route | the slope of step time against the number of handed-off layers, from measuring passes that differ only in the layer mask; or engine-side device stamps of the four ops on layers with no published request (needs a kernel stamp, not built) |
| `route_engine_ns` (g) | engine time one helper-served route would cost if the engine served it (host-pool read or local GEMM, whichever its plan uses) | from the engine-first measuring pass, which already knows the engine-held share and its step time |

The first experiment (helper budget cut to 256 MiB, so few layers are touched) decides whether F is large enough to be
worth building; if the step time does not fall toward the no-helper step, the cost is elsewhere (the kernels, see below) and
this design is not built.

## Where it is stored, and old records

A new calibration kind, `radiance.handoff_cost`, in `tools/bigcherry/core/schemas/calibration-kinds-v1.json`, keyed like
`radiance.live_policy` (engine cards, helper cards; plus the model for `g`). It is a new kind, not a new field of
`radiance.live_policy`, so no existing record's key version changes and no stored record is invalidated. A key without a
record means "not measured": the placement runs as today. When a record appears, its value enters the stored plan's key
through the owner-map inputs, so a stored plan made without it is measured again once, and no other stored plan is
touched.

## Card-free tests

In `experts_test.cpp`, on a built container fixture and a synthetic heat file:

1. With no cost input the owned set is byte-identical to the current one (golden).
2. With `F` set above the best layer's `R_l * g`, no layer is handed off; with `F = 0` the set equals test 1.
3. Raising `F` only removes layers (monotone), never adds, and never lowers the helper's owned bytes below its budget
   while a remaining layer has an unowned expert (capacity is re-spent).
4. Engine-first reserves the engine's hottest units before the layer filter, so the reservation is unchanged.
5. A counts-form and a hot-first heat file give the same result (the heat form is declared, see the heat-form change).

## What this does not fix

If the cost is in the kernels themselves (host-mapped header reads in publish and inject-prepare, four dispatch gaps), fewer
layers lower the total but each handed-off layer stays as dear. Device-resident header fields and fewer dispatches per
layer are separate changes, each needing a kernel edit and a kernel benchmark first.
