# Qwen4 packed cache on the R9700

RSC46 step 2 used the provisional Radiance 2.12.1 pin at `1be0ecc87` and
the Qwen4 changes at `7f52fbdb1`. The combined local build was
`a760deb1c72761e3c7902cf8f7acbeb3`. The serving default remains INT8.

## Kernel checks

[Per-case results](attention.csv) cover prefill, plain decode and gated
decode with rotation in libr4d. Each launch used two sequences, with the
second one token shorter than the listed context. Both used page size
four, reverse physical page order, eight query heads and one cache head
of width 256. The cases include partial final pages. Each row reused the
same pages for repeated launches.

The reference recomputed causal attention in double precision from the
stored keys, values and scales. It sampled six positions per sequence
(including repeats for short queries). Gated decode used a zero gate,
whose sigmoid is one half. The test also checked the rotated codes against
a width-128 Hadamard transform of the gated output. The largest relative
L2 error was below 0.002 for both formats. This measures kernel arithmetic.
The two cache formats used independent input encodings, so these errors
cannot establish model quality.

The packed store wrote 40 head rows through a reversed slot table. Every
key matched bit for bit and every value was within half a code.

## Graph and start

The offline graph at context 393216 and draft depth seven declared 1789
operations. The graph tool uses eight sequences. All 204 distinct device
bands with a match resolved outside libref. The trunk selected the H256
GQA8 page-four packed rows and the drafter selected H128 windowed INT8.

The live start used `qwen4-r9700-iq4r` with `kv-cache-dtype: bf16_i8`,
four slots and adaptive verification of one to seven proposals. The engine
listed all three packed attention rows, plain and fused packed stores and
INT8 draft attention. The table occupied 19.07 GiB in host RAM. A greedy
arithmetic request returned 4 for 2 + 2. A separate 192-token sample
took 35 decode steps at 11.34 ms per step.

| Same build and layout | Cache GiB | Total tokens | Full 393216-token sessions | Steps per 192 tokens | ms per step |
|---|---:|---:|---:|---:|---:|
| INT8 keys and values | 11.32 | 1058552 | 2 | 29 | 11.45 |
| BF16 keys and INT8 values | 11.32 | 710892 | 1 | 35 | 11.34 |

Both runs used four configured slots. The session column counts how many
can simultaneously reach the configured maximum within the shared cache.
The samples used the same prompt and generated different continuations.
These are startup and capacity checks only. A default change still needs
paired quality, retrieval and repeated throughput measurements.
