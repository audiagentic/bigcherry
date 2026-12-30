# HY01 on two RX 7900 XTX cards and one Radeon PRO R9700

30 December 2026. This is a single-client development experiment. The
[lab procedure](../../../tools/lab/hy41/README.md) gives the source, kernel
adaptation, layout, conversion and commands. The manifest identifies the
individual binaries over the 2140.7.1 runtime and contains the recorded HTTP
timings. The measured build used an incremental relink of the affected 2.14.0
objects. The rebuild script describes a private build of those targets.

## Controls and correctness

On the R9700 alone the original INT4 file with BF16 tables on disk, 32K BF16
cache and drafting off loaded in 31.8 seconds. It gave 82 for 37 + 45 at
6.67 decode tokens/s. No speedup ratio is inferred across different formats.

For the XTX port, the one-sequence kernel check with a 512-position context,
at most eight tokens and one case per selection passed 86 of 86 comparisons
with libref. The worst relative L2 error was 0.002661. No allocation guards
were damaged. This covered 13 selected plugin rows. It does not validate
every band or the fourteenth row (engram_ids_multi) independently.
The host KV test passed 146 checks including the latent INT8 regression.
Its 512 code bytes, 16 scale bytes and 128 rotary bytes require a 656-byte
row. The ordinary 580-byte shape failed on the first step.

## Live observations

Start the lab runtime fresh for each row. Send a temperature-zero request
for the sum of 37 and 45 with 48 output tokens and thinking off. The answer
began with 82, then the explanation reached the output cap. The 32K trial
reported 28.9 decode tokens/s on that response. Next run retrieve.py with
the section count below. The key sits one third of the way through repeated
weather text. Each exact response used six generated tokens and zero cached
input tokens. Stop the server after the request and check the session record.

| Sections | Prompt tokens | Answer | Time to first token (s) | Prompt tokens/s |
| ---: | ---: | --- | ---: | ---: |
| 640 | 9,649 | LEMON-7193 | 25.67 | 376 |
| 2,110 | 32,808 | LEMON-7193 | 81.42 | 403 |
| 8,260 | 131,209 | LEMON-7193 | 327.13 | 401 |

The runtime advertised 1,048,576 positions. Each rank backed 1,048,648
positions after rounding (8.46 GiB per rank), with zero host KV. The XTXs
each held 8,429 of their 20,992 expert shards and the R9700 held 14,280.
About 36.07 GiB of expert shards remained in RAM. The four shared Engram
tables occupied 60.24 GiB in pinned host memory after E4M3 conversion.
VRAM usage sampled during retrieval was approximately 23.74, 23.74 and
31.67 GiB. The 32K startup retained at least 75.9 GiB available RAM.
Some swap was already occupied, including growth during an earlier
single-card experiment. The measured three-card startup finished with
slightly more free swap than it began with.

The tests exercised text only, stock power, no draft or helper and 256-token
batches. Storage activity overlapped the trial. These figures are diagnostic.
They do not qualify E4M3 quality, sustained throughput, cache restore or full
million-token retrieval. Keep the original model and installed release.

The lab sample.cpp check read 64 evenly spaced windows of 64 rows per table,
1,572,864 scalar pairs in total. [Per-table results](engram-sample.txt)
give 2.58–2.60% relative L2 error against BF16. All sampled values were
finite. This measures changes to the table weights only.
