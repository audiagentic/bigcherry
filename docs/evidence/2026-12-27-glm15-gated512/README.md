# GLM15 6e gated IQ8R on gfx1100

The existing row dispatches to the native kernel from 512 rows. Below that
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
