# Flash-Next helper hand-off, re-measured (bc-radiance 2090.28.4, flashnext-4gpu)

One decode stream (chat request, 400 tokens, end-of-stream ignored), lab lane trace at level 1 on a plan measured
afresh, stock power. Instrumented: 22.9 ms a decode step over 150 steps is not a performance figure. Method:
`engines/radiance/components/moe-remote/ENG05_MAILBOX_TRACE.md` and `tools/lab/radiance/helper_trace_split.py`.

## Per layer (decode, four rows), medians in microseconds

| helper | publish stamp | engine work between publish and wait | engine wait | helper GPU time | round trip |
|---|---|---|---|---|---|
| 0 (7900 XTX) | 19.4 | 62.2 | 64.2 | 117.3 | 10.2 |
| 1 (7900 XTX) | 24.0 | 57.6 | 81.1 | 115.4 | 12.9 |
| 2 (RX 6900 XT) | 28.2 | 56.4 | 87.6 | 122.4 | 14.0 |

- The wait for the slowest helper is 90.9 us (p95 132). The slowest-fastest spread is 12.7 us (p95 72).
- The 6900 XT is the slowest helper in 55% of layer steps.
- The publish stamps step up about 4.4 us a helper, matching one fence per helper.
- Merge (add rows) time has no stamp in this trace and is not measured here.

## Publish kernel bench (R9700, `mailbox-publish-bench`, 3 helpers)

240 cases, 0 mismatches against the shipped kernel. One routes pass with one system fence saves 5.2-5.5 us a call
(26.8-30.2 us base); one routes pass alone saves 1.4-1.7 us.

## Reading

- The wait is mostly helper compute (115-122 us against a 10-14 us round trip). The split is close to the
  [2026-12-15 one](../2026-12-15-flashnext-step-split/README.md).
- One publish fence is worth about 0.25 ms a step (48 layers), about 1% of a step.
- Transfer is not the bound, so a CPU push into the cards has little to gain here.
- What remains large is helper compute, and starting it earlier (publishing the activation before the routes).
