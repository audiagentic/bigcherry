# Hy4.1 draft acceptance by workload

31 December 2026, HY01, ENG37 and ENG39. Private experiment using
the [four-device engine](../2026-12-31-hy41-xtx/README.md). The
[qualification plan](../../planning/active/tuning-radiance-engine/ENG39.md)
keeps drafting off for the throughput control.

## Decision

Keep the stock draft for interactive trials. For two proposals V3
increased median maths throughput by 4.9%, with less than 1% change
in either direction on the other workloads. Neither longer window
reliably beats stock depth two outside copying. Median generated
tokens/s after the first token across three requests follow.

| Weights | Window | Writing | Maths | Python | Copy |
|---|---|---:|---:|---:|---:|
| Off | 0 | 41.55 | 39.81 | 38.6 | 40.14 |
| Stock | 2 | 50.86 | 60.68 | 60.2 | 89.84 |
| Stock | 7 | 40.75 | 52.47 | 44.3 | 136.45 |
| Stock | adaptive 7 | 45.83 | 55.67 | 56.97 | 137.2 |
| V3 | 2 | 50.43 | 63.66 | 60.44 | 90.32 |
| V3 | adaptive 7 | 50.89 | 54.74 | 57.58 | 125.65 |
| V3 | 7 | 42.92 | 51.14 | 48.56 | 124.31 |

With the stock drafter, Python advanced 3.77 tokens per step at
depth seven versus 2.51 at depth two, but step time rose from 42.74
to 83.15 ms. The second XTX averaged 909 microseconds waiting on the
expert bank in the sampled calls at seven and 37 at two. This is a
lead for tuning verification width. The samples cannot attribute
the entire slowdown to one device.

Every probed configuration missed the same string-slice question,
including drafting off. Each probed draft matched 38 of the 40
short control prefixes. Only 3 to 5 of the 12 longer completions
matched the control exactly, including all three copy requests.
Do not infer numerical equivalence from the short questions. These
results do not justify replacing the weights or enabling drafting
in the throughput target.

All three candidate launches confirmed the private model path in
the native manifest and the XTX pair in the engine log. No run
increased the system swap-out or OOM counters. At least 85.14 GiB
of host RAM remained available. [Engine samples](process.tsv) show
zero process swap during observation. Sampling of the first V3 run
began partway through startup.

## Method

The [workload](../../../tools/lab/hy41/draft_workload.py) rotates four
kinds of prompt across three trials. Each request uses one client,
greedy sampling, thinking off, no cached prefix and up to 128 generated
tokens. Two warm-ups precede measurement. Every arm starts a separate
server under exclusive leases. These are small samples on one host.
A copy prompt rewards predictable text and should be judged separately.

The three tensor ranks use a R9700 and two XTXs.
The owner holds the attention state and the full 1,048,576-token INT8
pool. DFly projections use the XTX pair. The 6900 XT runs a single
queued INT8 expert bank with pre-summing. All seven arms use the same
20/46/46 cold split, fixed XTX residency, no pinned hot set on the
owner, no host KV, RAM Engram, 1,024 prompt rows and four-piece exact
exchange. This isolates drafting from placement changes. The separate
throughput control uses 34/39/39 and 4 GiB of host KV.

For each set of weights compare two and seven proposals and an
adaptive window capped at seven. Set draft-max-lanes to one and
draft-hybrid to off. The adaptive setting changes how many tokens are
proposed. The benchmark uses the same native verification path on both
checkpoints. It does not reproduce a different runtime's tree search.

## Source and checks

The [converter](../../../tools/lab/hy41/draft_weights.py) checks the
stock model directory and both downloaded digests. Reconstructing
[Tencent's draft](https://huggingface.co/tencent/Hy4.1-flash-INT4/tree/511b3709fccd1889fbc2f5abb8b957fbdbaf1872)
reproduced all 117 planes of 87 logical weights byte for byte.
[DBlaze V3](https://huggingface.co/nxtlvltech/DBlaze-FT-Hy4.1-Flash/tree/f1a8b9e82c3ed3a0f9a51d57c5540f894ed1c78d)
changed 99 planes in a private copy. The expert bank reads unchanged
expert data from the original. No model or heat file is distributed.

- [Requests](requests.tsv) preserves engine step totals, text digests
  and first-token time. [Rates](rates.tsv) gives median per-request
  decode speed after the first token. Step cost and accepted fraction
  pool counts across three requests. Proposals can extend past the cap.
- [Texts](texts.tsv) counts completions matching the draft-off digest.
  [Probes](probes.tsv) tracks 20 short answers and agreement with 40
  four-token prefixes from the earlier draft-off run. The two older
  probe runs had different warm-ups. These comparisons measure agreement
  and catch regressions. They do not establish general answer accuracy.
- [Waits](waits.tsv) uses differences between cumulative samples every
  512 calls within each request. It excludes partial intervals. Local
  and wait times overlap across ranks and cannot be summed as wall time.
- [Memory](memory.tsv) records minimum available RAM, system swap-out
  and OOM counters. [Inputs](inputs.tsv) and [manifest](manifest.json)
  identify local traces, builds and scripts. The converter at copy time
  and the committed version have separate hashes. The latter adds
  cleanup after a failed readback and an early destination check. Verify the tracked tables
  with `sha256sum -c SHA256SUMS` in this folder.
