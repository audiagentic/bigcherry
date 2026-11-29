# RHP11: 1,002 forced expert swaps under a serving load on flashnext-4gpu

29 November 2026. Lane build of #1855 (`radiance:stock:linux-radiance`, source slice `46e65caa…`, build id `ab960ffc…`;
its component tests passed 5/5, 48/48 and 40/40), `flashnext-4gpu` with two changes: power profile `stock` in place of
`efficient`, and another port. All four cards under one gpu lease, one start. Power limits and performance levels read
the same before and after.

The server ran as `bc-serve serve flashnext-4gpu … --lab-experiment tools/lab/radiance/rhp20/tail.experiment.json`: three
`auto_swap` steps (helper pairs 0/1, 0/2, 1/2), 334 repeats, one proposal per 104 completed helper lane requests. That
is a lab-profile plan, measured afresh and not stored; it carries no live policy. The load is the RHP20 one, run by
`drive.py.txt`: `stream-bench` with 6 streams, 12 repeats and 1,024 output tokens (MTP draft 3), beside the ten
`prefill-doc-44k@v1` prompts (40K to 61K measured tokens each).

## Result: the stress gate passes

| Check | Result |
|---|---|
| Stop check: expected / attempted / committed / aborted / in flight | 1002 / 1002 / 1002 / 0 / 0 |
| Resolved transactions in the helper log | 1002, ids unique and in order, epoch 1003 at the end |
| Pairs covered (0/1, 0/2, 1/2) | 334 each |
| CPU combine | 12,188 steps |
| Load | every request set finished (stream-bench exit 0, 10 of 10 prefills); 0 preemptions |
| Owner | `stop` 0, `serve` 0, state `stopped`, no errors, no GPU process left |

All swaps had resolved by the 06:35:22 UTC sample, about 4 minutes after the server was ready (30 s samples). All ten
prefills and the first part of the decode load ran while swaps were landing; the decode load went on for about 2.5 more
minutes. No extra load was needed.

Throughput, for the record only (no static control arm, so no cost of swapping is measured here): decode 289.8 tok/s
aggregate over the 12 repeats (repeat 1, beside the prefills, 40 tok/s with a 561 ms p95 event gap; repeats 2 to 12,
267 to 311 tok/s); document prefill median 3,234 tok/s.

## What this does not cover

- **One layer.** All 1,002 swaps were in layer 0 and moved 8 distinct experts (0 to 6, and 13). The schedule names only
  layers 0 and 1 in its `a_layer`/`a_expert` fields, which are helper ids; the runtime picks the pair, and it stayed in
  layer 0. The transaction protocol was exercised 1,002 times; moving experts across many layers was not.
- No numerical check: no KL arm, no per-expert identity probe, and the generated text was not checked.
- No zero-owner destination: all three helpers held experts throughout (9546, 9546, 5986).
- No live placement: forced swaps only. This is not evidence for the RHP16 policy.

The engine log's `layer N runtime slot map changed across ranks` lines name only layers 34, 44, 46 and 47. Those hold
protected experts, and the hook (`moe_remote_hook.cpp`, `publish_layer_map`) stores an all-local map for them, so a later
publish of the real map compares unequal and logs the line. They are not about the swapped layer.

`summary.json` has the per-repeat figures, the stop check and the transaction counts.
