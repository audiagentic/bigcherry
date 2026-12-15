# Where a Flash-Next decode step goes (bc-radiance 2090.25.0, flashnext-4gpu)

Two traces of one decode stream: engine dispatch timestamps (one pass in 16, engine card) and the helpers' own lane
trace (`tools/lab/radiance/helper_trace_split.py`). The lane trace run measured its plan afresh (103.8 tok/s, 24.4 ms a
step); the dispatch run reused a stored plan.

## Engine card, one step (26 passes)

The step takes 23.7 ms with about 1,480 dispatches, 49% of them ordered. The card is busy 20.9 ms of it and idle 2.8 ms
(12%). Summed kernel time per step (overlaps counted twice):

| family | ms | calls |
|---|---|---|
| integer matrix multiply | 8.6 | 216 |
| hyper-connection kernels (read and down, write, up) | 7.9 | 96 each |
| mailbox wait for helper results | 3.5 | 48 (72 µs each) |
| mailbox add-rows, publish, route mark | 3.9 | 48 each |
| expert maths on the engine card | 1.8 | 48 |

## Helpers, per layer per step

Median engine wait 89 µs (p95 130). Helper run time 108-117 µs a call on four rows; round trip 10-18 µs. The engine's own work
between handing off and waiting is about 50 µs, so the wait is the helpers' compute, not transport. Helper 2 (the
gfx1030 card) is the slowest in 73% of layer-steps; the slowest-fastest spread is 14 µs (p50), 71 µs (p95), 17% of the
wait.

Reading: about 6.6 ms of the step (48 layers at about 137 µs) is spent handing a layer to the helpers and waiting.
Shrinking the helpers' expert work per layer, or keeping more experts on the engine card, moves that directly.
