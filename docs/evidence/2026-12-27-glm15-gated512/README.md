# GLM15 6e gated IQ8R on gfx1100

The parked candidate dispatches to the native kernel from 512 rows. Below that
it keeps the original launcher including chained decode. The row priority,
weight layout and chain declaration stay the same.

One XTX compared the original launcher (A, library hash beginning 355b804b)
with the native launcher (B, 8cb20243) linked against the same other objects.
The harness checked 4,416 pairs byte for byte, including codes, scales,
optional BF16 products, untouched padding, chaining and 511/512/513 rows.
All matched. It also checked rejection of zero rows.

The nine additional cases measured unchained launches. Each size warmed for
at least two seconds. Each block ran eight warm launches then timed 64 with
device events. In blocks.txt the fields after TIME are rows, width, self-test
flag (1 compares A with A), block number, order label and microseconds per
launch. Each test used ABBA BAAB four times. In timings.txt AB and BA are
median paired B/A by launch order. AA is the ratio of the two control medians.

B was faster in both orders at all nine points. Only two passed the original
1% stability check on the control ratio and first-half versus second-half
medians of each arm. The other seven retain their UNDECIDED labels. In
particular at 512 by 5120 the maximum half drift was 2.39% against gains
of 1.74% and 3.25%. These are kernel timings. They do not measure request
latency or throughput.

## Served checks on two XTX cards

On 27 December, four fresh starts used the same stock 092e95c3 build and
`glimmer15-tp2-xtx-iq8r`. The candidate replaced just libr3d-bc with the
plugin built at 365d1f380 (SHA256 84ef92d096e9ecf37609fb037cb6059202b4ee886f9bdc41b520bed1891ac37d).
All four starts passed three retrievals and three short answers, produced the
same greedy text and logged no faults. The candidate medians were about 10 ms slower in both pairs. Cold 8K time to first token was
2.906–2.912 s on stock and 2.917–3.095 s on the candidate. One-client
decode took 29.02/29.07 ms per step on stock and 29.56/29.07 on the
candidate. Eight-client step counts varied too much to compare.

### Reverse-order repeat

One warm-up per start, then twelve independent cold 8,192-token prompts
using the same seeds at each start. All values are seconds to first token.
The candidate won the first pair by 11.2 ms and lost the second by 4.9 ms.
Medians increased throughout the run. No serving gain was measured.

```text
n1-new RESULT median 2.9129 values 2.9026 2.8994 2.9074 2.9103 2.9110 2.9110 2.9149 2.9183 2.9224 2.9220 2.9218 2.9201
n2-base RESULT median 2.9241 values 2.9116 2.9141 2.9209 2.9230 2.9197 2.9195 2.9252 2.9263 2.9282 2.9268 2.9315 2.9374
n3-base RESULT median 2.9351 values 2.9255 2.9262 2.9234 2.9297 2.9309 2.9350 2.9352 2.9407 2.9395 2.9427 2.9399 2.9419
n4-new RESULT median 2.9400 values 2.9289 2.9258 2.9399 2.9339 2.9382 2.9418 2.9389 2.9436 2.9424 2.9410 2.9469 2.9402
```

### Trace and decision

Parked, not shipped. The repeat was mixed. It establishes neither a
consistent slowdown nor a serving gain. Both the base and candidate
aborted the six-token request under rocprofv3 before the timed prompts.
Neither trace contained a gated_iq8r dispatch. On the last attempt
the base stalled again and the tester stopped the candidate. The launcher received RADIANCE_AQL_CHAIN=0 but the engine logged "chained launches: on", so disabling chaining was unverified.
Those traces also lack the candidate kernel. This leaves in-place performance
unmeasured. The bench result alone cannot settle it.

Reopen when a served trace captures the same prompt pieces of at least 512
rows on both cards, with matching launch counts and sizes. Check that the new
kernel runs only in the candidate and lowers both median device time and
total time per prompt on each card. The [trial source](https://github.com/audiagentic/bigcherry/pull/3899)
is preserved at commit 365d1f380.
