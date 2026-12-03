# Decode weight load scheduling pilot

The matched gfx1030 RX 6900 XT pilot tested the isolated warm H13a gate/up
projection row. The baseline loads four packed weight chunks at a time (U4).
The U1 and U2 variants change only that load schedule. Independent offline builds
confirmed the default kernel's machine bytes match the baseline on gfx1030 and
gfx1100. Both variants produce different instruction streams.

One gpu3 lease ran 44 fresh benchmark processes on two frozen fixture orderings.
Each recorded six batches of ten repetitions and a separate checked launch.
Every process passed device/receipt admission and the independent 12,800-element
BF16 output check. Outputs were byte-identical across arms within each fixture.
[Process evidence](decode-load-pilot.json) retains the raw batch arrays, artifact
and receipt digests, and per-run output digests.

Each process is summarized by its median batch time. A/A reports the second
process divided by the first. Candidate ratios divide the median of two candidate
processes by the median of two corresponding baseline processes. Lower is faster.

| Fixture | A/A range | U1 ABBA / BAAB | U2 ABBA / BAAB |
| --- | --- | --- | --- |
| Identity | 0.95283–1.04036 | 1.01022 / 1.00202 | 1.00474 / 1.00065 |
| Swapped | 0.99094–1.00238 | 1.00161 / 1.01561 | 1.00375 / 0.98944 |

Neither variant showed a repeatable improvement across order and fixture. The
only candidate block below 1.0 reversed direction in the opposite order. These
data support closing the candidate for lack of demonstrated benefit. Three A/A
pairs per fixture leave small effects unresolved, and this test measures one
warm projection row. It establishes neither an equivalence bound nor a decode
throughput effect.

For a separately motivated follow-up on one variant, budget at least 29 fresh A/A
pairs per fixture for the existing 95%-confidence, 90th-percentile repeatability
calibration. With 29 four-process candidate blocks per fixture, balanced across
ABBA and BAAB, that is 348 fresh processes. The pilot used about 113 seconds for
44 processes including checks. At that rate, allow about 15 minutes of execution
and a 20–25 minute gpu3 window for setup and validation. This is a planning
estimate. The predeclared minimum useful effect and observed calibration
dispersion determine whether that budget can resolve the target effect.
