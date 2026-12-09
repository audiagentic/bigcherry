# RHP25: what an idle remote-MoE node costs (2026-12-09)

Method: the engine's own dispatch timestamps (`RADIANCE_AQL_STAMP=4`: every dispatch of every fourth pass on card 0 gets a completion signal, the packet processor writes its start and end; nothing else changes and the queues run the pass as unstamped). Qwen4 IQ8R, two 7900 XTX ranks, one R9700 head helper owning five of 40 layers (heat file seeded to five layers, budget 1 GiB), decode with DFlash2 depth 3, one 96-token greedy prompt, histogram on. Two builds, each one launch under a `gpu` lease: base (main, all 40 layers keep mailbox ops, 35 of them idle in a step) and dev (rad0106 route observer, 5/40 layers keep mailbox ops, the 35 dropped layers run one counting kernel each). The decode tape is the pass shape seen in all ten sampled passes (1164 records on base, 919 on dev, over both ranks). Gaps are start minus the previous end on the same queue.

## Floor

Any dispatch in the ordered chain follows the previous one after a median of **3.16 us** (p10 3.08, min 2.96; chained dispatches 3.20), whatever the kernel is; the shortest kernels run about **1 us** (min 0.96, p5 1.16). So a graph node costs at least about **4 us** on this backend.

## Per layer, one decode pass, idle layer, rank 0 (median duration; gap before it)

| kernel | duration us | gap before us |
|---|---|---|
| mailbox_publish_kernel | 16.1 | 3.2 |
| mailbox_route_mark_kernel | 2.4 | 3.2 |
| mailbox_add_wait_kernel | 3.4 | 3.2 |
| mailbox_add_finish_kernel | 1.8 | 3.2 |
| mailbox_inject_init_kernel | 1.0 | 3.2 |
| mailbox_inject_kernel | 1.2 | 3.1 |
| **total, six dispatches** | **26.0** | **19.1** |

An idle layer on base therefore costs about **45 us** per pass (floor for six dispatches: about 25 us). The dev counting kernel for a dropped layer is 2.1 us plus its 3.2 us gap, **5.3 us**. Dropped layers per pass: 28 on rank 0, so the pruned graph saves about 28 x 40 us = **1.1 ms per pass**, which matches the measured ABBA gain (204.8 and 203.3 against 187.7 tok/s, about 1.2 to 1.3 ms per step, docs/evidence/2026-12-09-rhp24-route-observer).

The earlier estimate of 12 us per node was the per-operator average: 40 us per idle layer over three operators is about 13 us each; per dispatch it is 7 us.

## Where the excess over the floor is

- Dispatch gaps: six gaps of 3.2 us are 19 us of the 45 us and are the floor of the chain, not of any kernel. Only fewer dispatches reduce them: the add pair (wait, finish) and the inject pair (init, kernel) are four dispatches that could be two, and route_mark could join its neighbour.
- `mailbox_publish_kernel` is 16 us, 15 us above a no-op. It runs for an idle layer (it validates the ticket and device stamp, resets the published counters, scans the route ids, may stage activations). That is the one kernel where an early-out on "no helper-owned route in this step" could pay, but it also publishes the ticket every pass, so what can be skipped needs reading of the kernel, not guessing.

Not measured here: the same table for a busy layer; a step with more than one sequence; the engine on the R9700 or Flash-Next layouts. Raw stamp files are kept in the task scratch folder, not in the repository.
