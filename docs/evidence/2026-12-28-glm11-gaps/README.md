# GLM11 remaining upstream comparisons

On Radiance 2130.7.0, the upstream RX 7900 XTX row `gemm_nt_q_w2a8_halo` beat
`gemm_w2a8_nt_bc` at all 26 draft projection sizes in both orders. Both use
128-element groups, K divisible by 128 and N divisible by 16. Both reported
zero scratch bytes. The local row advertised chain level 2 and upstream level 1.
These device timings do not measure serving speed.

[Paired timings](paired.tsv) give microseconds per case. Order 0 puts the local
library first, order 1 puts upstream first. Each ratio below divides the sum
of upstream times by the sum of local times in that order, counting each size
once. A ratio below one favours upstream.

| GPU | Operation | N × K or width | Cases | Order 0 | Order 1 |
|---|---|---|---:|---:|---:|
| XTX | W2A8 Qwen4 | 124160 × 2048 | 6 | 0.55 | 0.56 |
| XTX | W2A8 Glimmer | 67456 × 6656 | 7 | 0.53 | 0.53 |
| XTX | W2A8 27B | 82816 × 5120 | 7 | 0.49 | 0.48 |
| XTX | W2A8 NemoChonk | 87424 × 3072 | 6 | 0.56 | 0.56 |
| XTX | W4 expert up | 768 × 2560 | 5 | 0.74 | 0.75 |
| XTX | W4 expert down | 2560 × 384 | 5 | 0.47 | 0.46 |
| XTX | Qwen4 router | 2048 | 7 | 1.19 | 1.18 |
| XTX | Inverse scatter | 164 experts, top 10 | 13 | 1.02 | 1.02 |
| RX 6900 XT | Gather | 2048 | 12 | 0.40 | 0.40 |
| RX 6900 XT | Gather | 2560 | 12 | 1.14 | 1.13 |
| RX 6900 XT | INT8 expert | 1024 × 2048 | 5 | 0.86 | 0.87 |
| RX 6900 XT | INT8 expert | 2048 × 512 | 5 | 2.03 | 2.04 |

The local router wins through 16 rows. Upstream wins at 32 and 64. Scatter is
close except at 4096 rows, where the local row takes about 13.1 µs against
15.8 µs. The scatter fixture represents the earlier 164-expert split.

The Flash-Next TP2 test uses INT8 activations and the fixed nonlinear W4 codebook.
Local wins both projections at eight rows and down at 32 and 128. Upstream wins
both at 2048, which dominates both sums. This fixture does not establish the
relative frequency of these sizes on a served layout.

The local helper gather wins at every Flash-Next width-2560 size. Upstream
wins at width 2048 from 256 rows in the Qwen4 trial. That single width does
not establish a general launch rule. Keep both local helper operations.
The 6900 XT ran on its own card while another job used the other three cards.

## Method

The unit harness replayed the recorded M0 shapes with each card's own library
and its BigCherry plugin. It used one GPU, disabled cached results and timed
the device rows in both library orders. The helper comparison excluded generic
rows. The router had its per-instance state initialised before timing. For expert
tables, separate slots held copies of one drawn expert to bound host setup time.

For W2A8, the fixture supplies scale and zero planes through each row's
relayout hook. The harness required that hook to produce the stored bytes.
It skipped conversion of the two planes alone to a logical weight tensor.

## W2A8 output check

All 26 [full BF16 output hashes](hashes.tsv) match. The check uses FNV-1a
over the entire output buffer. Activations range from −7 to 7 with row scale
1/128. Group scales are 1/256 or 1/128. Zero points are 1 or 2. Each 128-value
activation group contributes its actual sum at the group-major offset, with
the row count rounded up to 16 for the stride.

The initial timing fixture drew independent operands. It gave different hashes
at all 26 sizes when read back. The local kernel subtracts the zero-point term
using the supplied activation sum. Upstream subtracts the zero point before
the dot product. The two expressions agree only with consistent sums and
valid zero points. The hash check uses those inputs separately from timing.

## Serving checks

The PR plugin ran in a private copy of Radiance 2130.8.0, lane build
`d10ea67bb26b906ec1dff7f56722bae7`. The SHA-256 of `libr3d-bc.so` was
`9f99ef7a45c1234db12ec31526f95801feb07c67f8907429a2190dca7c433c6d`.
Both production layouts selected `gemm_nt_q_w2a8_halo` from `libr3d`
in the rank-zero graph. The stock control selected `gemm_w2a8_nt_bc`.
The canary completion contained Paris in all three starts.

For draft acceptance, one client requested 256 greedy tokens after 512
input tokens drawn by Python Random(100) from [1000, 50000). The text
hash covers a separate fixed 256-token greedy completion on the integer
and primes prompt from [the earlier check](../2026-12-28-glm11-upstream/README.md).

| Layout and build | Accepted / proposed | Steps | Text SHA-256 prefix |
|---|---:|---:|---|
| qwen27b-tp3-long-q8, earlier #3976 | 156/658 | 95 | 1d8a378d726c |
| qwen27b-tp3-long-q8, stock 2130.8.0 | 172/652 | 97 | 1d8a378d726c |
| qwen27b-tp3-long-q8, PR | 177/666 | 99 | 1d8a378d726c |
| nemochonk-tp3-xtx, earlier #3976 | 188/210 | 71–72 | 45b01e259887 |
| nemochonk-tp3-xtx, PR | 188/207 | 71 | 45b01e259887 |

The same-release 27B acceptance rates were 26.38% and 26.58%. We treated
the 0.20 percentage point difference as run variation. One start per arm
does not quantify that variation. The earlier comparison used a different
build. These checks support no claim about serving speed.
